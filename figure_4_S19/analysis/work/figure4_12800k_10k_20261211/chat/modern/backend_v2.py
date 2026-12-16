"""Native language-model interfaces for eight trainable cell prefix embeddings."""
import importlib.util
import copy
import json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, Mxfp4Config
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text())


def load_reference_chat(output):
    source = ROOT / 'scgpt_shared_chat_reuse/scripts/chat.py'
    spec = importlib.util.spec_from_file_location('reference_cell_chat', source)
    module = importlib.util.module_from_spec(spec)
    # Keep update counts and optimizer/scoring identical; allow the allocated wallclock
    # for larger models rather than inheriting the old 7B allocation's short time cap.
    source_text = source.read_text()
    assert 'time_limit=2200 if pilot else 19000' in source_text
    source_text = source_text.replace('time_limit=2200 if pilot else 19000',
                                      'time_limit=6600 if pilot else 42000')
    exec(compile(source_text, str(source), 'exec'), module.__dict__)
    module.BASE = Path(output)
    module.DATA = module.BASE / 'data/conversations'
    return module


def template_kwargs(run):
    family = run['identity']['lm_family']
    if family == 'Qwen':
        return {'enable_thinking': False}
    if family == 'gpt-oss':
        return {'reasoning_effort': 'low'}
    if family == 'Gemma':
        return {'enable_thinking': False}
    return {}


def encode_conversation(tokenizer, messages, kwargs, generation=False):
    """Supervise assistant bodies/end markers; native templates need not be prefix compatible."""
    if generation:
        assert messages[-1]['role'] == 'user'
        ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=True, **kwargs)
        if 'reasoning_effort' in kwargs:
            # Harmony supports a native final-channel prefix; directly supervise/generate short answers.
            ids += tokenizer.encode('<|channel|>final<|message|>', add_special_tokens=False)
        if len(ids) > 512:
            raise ValueError('Conversation exceeds fixed 512 text-token cap')
        return ids, [-100] * len(ids)
    final = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, add_generation_prompt=False, **kwargs)
    labels = [-100] * len(final)
    if getattr(tokenizer, 'is_fast', False):
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **kwargs)
        encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        assert encoded['input_ids'] == final, 'Native template tokenization changed'
        spans = []
        for index, message in enumerate(messages):
            if message['role'] != 'assistant':
                continue
            marker = 'CELLANSWERSPAN_%d_7f841b3e' % index
            assert all(marker not in x['content'] for x in messages)
            modified = copy.deepcopy(messages)
            modified[index]['content'] = marker
            tagged = tokenizer.apply_chat_template(modified, tokenize=False, add_generation_prompt=False, **kwargs)
            assert tagged.count(marker) == 1
            start = tagged.index(marker)
            body = message['content'].strip()
            assert tagged.replace(marker, body) == rendered, 'Template transforms answer text: requires explicit audit'
            end = start + len(body)
            # Retain the model-native stop token as answer supervision, without headers or separators.
            ending = next((x for x in ('<|im_end|>', '<turn|>', '<|return|>', '<|end|>', '</s>')
                           if rendered.startswith(x, end)), None)
            spans.append((start, end + (len(ending) if ending else 0)))
        for i, (start, end) in enumerate(encoded['offset_mapping']):
            if end > start and any(start >= a and end <= b for a, b in spans):
                labels[i] = final[i]
        assert any(x != -100 for x in labels), 'No answer tokens were supervised'
        if len(final) > 512:
            raise ValueError('Conversation exceeds fixed 512 text-token cap')
        return final, labels
    for index, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        before = tokenizer.apply_chat_template(messages[:index], tokenize=True, return_dict=False, add_generation_prompt=True, **kwargs)
        if 'reasoning_effort' in kwargs:
            before += tokenizer.encode('<|channel|>final<|message|>', add_special_tokens=False)
        after = tokenizer.apply_chat_template(messages[:index + 1], tokenize=True, return_dict=False, add_generation_prompt=False, **kwargs)
        if after[:len(before)] != before:
            raise ValueError('Native chat template is not prefix compatible; implement and audit a family-specific mask')
        common = 0
        for a, b in zip(after, final):
            if a != b:
                break
            common += 1
        if common <= len(before):
            raise ValueError('Native template changed earlier answer content')
        # Assistant body and its native end marker are supervised; headers and cell prefix are masked.
        labels[len(before):common] = after[len(before):common]
    assert any(x != -100 for x in labels), 'No answer tokens were supervised'
    if len(final) > 512:
        raise ValueError('Conversation exceeds fixed 512 text-token cap')
    return final, labels


def final_answer(tokenizer, ids, family):
    """Extract only native final-channel content; never convert analysis into a label."""
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    if family == 'gpt-oss' and '<|channel|>analysis' in raw and '<|channel|>final' not in raw:
        return ''
    if family == 'gpt-oss' and '<|channel|>final' in raw:
        raw = raw.split('<|channel|>final', 1)[1]
        raw = raw.split('<|message|>', 1)[-1]
        for marker in ('<|endoftext|>', '<|end|>', '<|return|>'):
            raw = raw.split(marker, 1)[0]
        return raw.strip()
    if family == 'Gemma' and '<|channel>thought' in raw:
        if '<channel|>' not in raw:
            return ''
        raw = raw.split('<channel|>', 1)[1]
        tokens = tokenizer(raw, add_special_tokens=False)['input_ids']
        return tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if family in ('Qwen', 'Gemma') and '<think>' in raw:
        if '</think>' not in raw:
            return ''
        raw = raw.split('</think>', 1)[1]
        tokens = tokenizer(raw, add_special_tokens=False)['input_ids']
        return tokenizer.decode(tokens, skip_special_tokens=True).strip()
    return tokenizer.decode(ids, skip_special_tokens=True).strip()


class SharedChat(nn.Module):
    def __init__(self, run, asset_dir):
        super().__init__()
        self.run = run
        self.family = run['identity']['lm_family']
        self.tokenizer = AutoTokenizer.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
        if self.family == 'gpt-oss':
            # Freeze the native system date across training, generation and future resumes.
            self.tokenizer.chat_template = self.tokenizer.chat_template.replace(
                'strftime_now("%Y-%m-%d")', repr(run['runtime']['fixed_prompt_date']))
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(asset_dir, local_files_only=True, trust_remote_code=False)
        multimodal = config.model_type in ('qwen3_5', 'gemma4_unified', 'llama4')
        loader = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
        options = dict(local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
                       attn_implementation=run['runtime'].get('attention_implementation', 'sdpa'), low_cpu_mem_usage=True)
        if self.family == 'gpt-oss':
            options['quantization_config'] = Mxfp4Config(dequantize=True)
        # Single GPU for Qwen/Gemma/gpt-oss; no inference device_map for training.
        if torch.cuda.device_count() != 1:
            raise RuntimeError('This backend has only been implemented for one GPU; multi-GPU Llama requires a validated training strategy')
        base = loader.from_pretrained(asset_dir, **options).cuda()
        text_config = config.get_text_config()
        assert text_config.hidden_size == run['runtime']['hidden_size']
        base.config.use_cache = False
        adapter_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=.05,
                                    target_modules=run['runtime']['lora_target_modules'],
                                    bias='none', task_type='CAUSAL_LM')
        self.lm = get_peft_model(base, adapter_config)
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.adapter = nn.Sequential(nn.Linear(768, 512), nn.GELU(),
                                     nn.Linear(512, 8 * text_config.hidden_size)).cuda()
        nn.init.normal_(self.adapter[-1].weight, std=.001)
        nn.init.zeros_(self.adapter[-1].bias)
        self.hidden = text_config.hidden_size
        self.asset_revision = run['identity']['revision']
        self.template_options = template_kwargs(run)

    def pack(self, batch, embeddings, control='correct', generation=False):
        prefix = self.adapter(embeddings.float()).reshape(-1, 8, self.hidden).to(torch.bfloat16)
        sequences, labels, masks = [], [], []
        for i, row in enumerate(batch):
            ids, lab = encode_conversation(self.tokenizer, row['messages'], self.template_options, generation)
            text = self.lm.get_input_embeddings()(torch.tensor(ids, device=embeddings.device))
            cell = prefix[i] * (0 if control == 'zero' else 1)
            sequences.append(torch.cat((text[:1], cell, text[1:]), dim=0))
            labels.append(torch.tensor(lab[:1] + [-100] * 8 + lab[1:], device=embeddings.device))
            masks.append(torch.tensor([1] + ([0] * 8 if control == 'zero' else [1] * 8) + [1] * (len(ids) - 1),
                                      device=embeddings.device))
        length = max(len(x) for x in sequences)
        padded, padded_labels, padded_masks = [], [], []
        for s, l, m in zip(sequences, labels, masks):
            n = length - len(s)
            pair = (n, 0) if generation else (0, n)
            padded.append(F.pad(s, (0, 0) + pair))
            padded_labels.append(F.pad(l, pair, value=-100))
            padded_masks.append(F.pad(m, pair))
        mask = torch.stack(padded_masks)
        positions = mask.long().cumsum(-1) - 1
        positions.masked_fill_(mask == 0, 0)
        if self.family == 'Qwen':
            positions = positions.unsqueeze(0).expand(3, -1, -1)
        return dict(inputs_embeds=torch.stack(padded), attention_mask=mask,
                    position_ids=positions, labels=torch.stack(padded_labels))

    def loss(self, batch, embeddings, control='correct', per_example=False):
        inputs = self.pack(batch, embeddings, control)
        labels = inputs.pop('labels')
        output = self.lm(**inputs, use_cache=False)
        logits, targets = output.logits[:, :-1].float(), labels[:, 1:]
        valid = targets.ne(-100)
        values = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                 ignore_index=-100, reduction='none').reshape_as(targets)
        counts = valid.sum(1)
        assert (counts > 0).all()
        return values.sum(1) / counts if per_example else values.sum() / counts.sum()

    @torch.no_grad()
    def generate_answers(self, batch, embeddings, control='correct'):
        self.eval()
        inputs = self.pack(batch, embeddings, control, generation=True)
        inputs.pop('labels')
        # Native generation handles causal/vision-language position bookkeeping.
        inputs.pop('position_ids')
        ids = self.lm.generate(**inputs, max_new_tokens=96, do_sample=False, num_beams=1,
                               use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
        return [final_answer(self.tokenizer, x.tolist(), self.family) for x in ids]
