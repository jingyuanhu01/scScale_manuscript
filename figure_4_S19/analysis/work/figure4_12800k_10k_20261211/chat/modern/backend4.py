"""Autograd-preserving four-device Llama pipeline; no inference dispatch hooks."""
from pathlib import Path
import importlib.util
import torch
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import LoraConfig, get_peft_model

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path('@ROOT@/work/figure4_12800k_10k_20261211/chat/modern/backend_v2.py')
spec = importlib.util.spec_from_file_location('pinned_native_backend', SOURCE)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
load_reference_chat = native.load_reference_chat


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(move(v, device) for v in value)
    if isinstance(value, list):
        return [move(v, device) for v in value]
    if isinstance(value, dict):
        return {k: move(v, device) for k,v in value.items()}
    return value


def place(module, device):
    module.to(device)
    def before(m, args, kwargs):
        return move(args, device), move(kwargs, device)
    module.register_forward_pre_hook(before, with_kwargs=True)


original_encode = native.encode_conversation


def encode(tokenizer, messages, options, generation=False):
    ids, labels = original_encode(tokenizer, messages, options, generation)
    if not generation:
        # Native Llama assistant turn terminators belong to the answer loss.
        stops = {tokenizer.convert_tokens_to_ids(t) for t in ['<|eot|>', '<|eom|>']}
        assert None not in stops and len(stops) == 2, 'Native Llama4 end markers missing'
        for i in range(1, len(ids)):
            if ids[i] in stops and labels[i-1] != -100:
                labels[i] = ids[i]
    return ids, labels


native.encode_conversation = encode


class SharedChat(native.SharedChat):
    def __init__(self, run, asset_dir):
        nn.Module.__init__(self)
        assert torch.cuda.device_count() == 4, 'Exactly four allocated GPUs required'
        self.run = run
        self.family = 'Llama'
        self.tokenizer = AutoTokenizer.from_pretrained(asset_dir, local_files_only=True)
        assert run['runtime']['quantization'] == 'none'
        print('LLAMA_LOAD_BF16_CPU_THEN_EXPLICIT_PIPELINE', flush=True)
        base = AutoModelForImageTextToText.from_pretrained(
            asset_dir, local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, attn_implementation='sdpa', low_cpu_mem_usage=True)
        assert all(p.device.type == 'cpu' for p in base.parameters())
        base.config.use_cache = False
        self.hidden = base.config.text_config.hidden_size
        assert self.hidden == 5120 == run['runtime']['hidden_size']
        self.lm = get_peft_model(base, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=.05,
            target_modules=run['runtime']['lora_target_modules'], bias='none', task_type='CAUSAL_LM'))
        self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        text = base.language_model.model
        assert len(text.layers) == 48
        text.embed_tokens.to('cuda:0')
        text.rotary_emb.to('cuda:0')
        for i, layer in enumerate(text.layers):
            place(layer, 'cuda:%d' % (i // 12))
        place(text.norm, 'cuda:3')
        place(base.language_model.lm_head, 'cuda:3')
        # Return logits to the input device for the fixed loss and generation loop.
        base.language_model.lm_head.register_forward_hook(lambda m,a,y: y.to('cuda:0'))
        # Vision weights remain frozen on CPU; text-only calls never execute them.
        self.adapter = nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,8*self.hidden)).to('cuda:0')
        nn.init.normal_(self.adapter[-1].weight,std=.001)
        nn.init.zeros_(self.adapter[-1].bias)
        self.asset_revision = run['identity']['revision']
        self.template_options = {}
        self.device_weight_bytes = {str(i): sum(p.numel()*p.element_size() for p in self.parameters()
                                              if p.device == torch.device('cuda',i)) for i in range(4)}
        print('LLAMA_PIPELINE_WEIGHT_BYTES', self.device_weight_bytes, flush=True)
