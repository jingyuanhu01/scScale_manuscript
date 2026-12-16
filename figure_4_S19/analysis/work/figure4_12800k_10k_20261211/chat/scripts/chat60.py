"""Shared Mistral, answer-only loss, deterministic grounding controls, resumable LoRA."""
import os,json,time,random,math,hashlib,argparse,signal,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data/conversations'
PILOT_CHECKPOINTS=[0,12,27]
SEED=2026092902
STOP=False
def stop(signum,frame):
 global STOP
 STOP=True
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGUSR1,stop)
def read(p):return json.loads(Path(p).read_text())
def write(p,z):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(z,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def seed():random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
def records(split):
 with open(DATA/f'{split}.jsonl') as h:return [json.loads(x) for x in h]
def encode(tokenizer,messages):
 previous=[];labels=[]
 for i,m in enumerate(messages):
  ids=tokenizer.apply_chat_template(messages[:i+1],tokenize=True)
  assert ids[:len(previous)]==previous,'Chat template changed earlier token prefix'
  labels.extend(ids[len(previous):] if m['role']=='assistant' else [-100]*(len(ids)-len(previous)))
  previous=ids
 assert len(previous)==len(labels)
 if len(previous)>512:raise ValueError(f'Conversation exceeds fixed 512 text-token cap: {len(previous)}')
 return previous,labels
class CellAdapter(nn.Module):
 def __init__(self,hidden=4096):
  super().__init__();self.hidden=hidden;self.net=nn.Sequential(nn.Linear(768,512),nn.GELU(),nn.Linear(512,8*hidden))
  nn.init.normal_(self.net[-1].weight,std=.001);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x).reshape(-1,8,self.hidden)
class SharedChat(nn.Module):
 def __init__(self):
  super().__init__();asset=read(BASE/'assets/mistral.json');assert asset['status']=='PASS'
  self.tokenizer=AutoTokenizer.from_pretrained(asset['path'],local_files_only=True)
  self.tokenizer.pad_token=self.tokenizer.eos_token
  base=AutoModelForCausalLM.from_pretrained(asset['path'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',low_cpu_mem_usage=True).cuda()
  base.config.use_cache=False
  config=LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=['q_proj','k_proj','v_proj','o_proj'],bias='none',task_type='CAUSAL_LM')
  self.lm=get_peft_model(base,config);self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
  self.adapter=CellAdapter(base.config.hidden_size).cuda()
  self.asset_revision=asset['revision']
 def pack(self,batch,embeddings,control='correct',generation=False):
  vectors=self.adapter(embeddings.float()).to(torch.bfloat16)
  if control=='zero':vectors=vectors*0 # masks also remove the tokens; no biased adapter(0) surrogate.
  seq=[];labs=[];masks=[]
  for i,r in enumerate(batch):
   ids,labels=encode(self.tokenizer,r['messages'])
   if generation:assert r['messages'][-1]['role']=='user'
   ids=torch.tensor(ids,device=embeddings.device,dtype=torch.long);text=self.lm.get_input_embeddings()(ids)
   seq.append(torch.cat((text[:1],vectors[i],text[1:]),dim=0))
   labs.append(torch.tensor(labels[:1]+[-100]*8+labels[1:],device=embeddings.device))
   masks.append(torch.tensor([1]+([0]*8 if control=='zero' else [1]*8)+[1]*(len(ids)-1),device=embeddings.device))
  length=max(len(s) for s in seq);padded=[];outlabels=[];outmasks=[]
  for s,l,m in zip(seq,labs,masks):
   n=length-len(s)
   if generation:
    padded.append(F.pad(s,(0,0,n,0)));outlabels.append(F.pad(l,(n,0),value=-100));outmasks.append(F.pad(m,(n,0)))
   else:
    padded.append(F.pad(s,(0,0,0,n)));outlabels.append(F.pad(l,(0,n),value=-100));outmasks.append(F.pad(m,(0,n)))
  mask=torch.stack(outmasks);positions=mask.long().cumsum(-1)-1;positions.masked_fill_(mask==0,0)
  return dict(inputs_embeds=torch.stack(padded),attention_mask=mask,position_ids=positions,labels=torch.stack(outlabels))
 def loss(self,batch,embeddings,control='correct',per_example=False):
  inputs=self.pack(batch,embeddings,control);labels=inputs.pop('labels')
  result=self.lm(**inputs,use_cache=False)
  logits=result.logits[:,:-1].float();targets=labels[:,1:];valid=targets.ne(-100)
  loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1),ignore_index=-100,reduction='none').reshape_as(targets)
  counts=valid.sum(1);assert (counts>0).all()
  return loss.sum(1)/counts if per_example else loss.sum()/counts.sum()
 @torch.no_grad()
 def generate_answers(self,batch,embeddings,control='correct'):
  self.eval();p=self.pack(batch,embeddings,control,generation=True);p.pop('labels');p.pop('position_ids')
  # With inputs_embeds only, HF returns newly generated IDs, without prompt IDs.
  out=self.lm.generate(**p,max_new_tokens=96,do_sample=False,use_cache=True,pad_token_id=self.tokenizer.pad_token_id,eos_token_id=self.tokenizer.eos_token_id)
  return self.tokenizer.batch_decode(out,skip_special_tokens=True)

class Inputs:
 def __init__(self):
  self.bank=[np.load(BASE/f'outputs/aligned/checkpoint_{i:02d}.npy',mmap_mode='r') for i in range(60)]
  self.train=records('train');self.val=records('validation');self.subsets=read(DATA/'evaluation_subsets.json')
  self.train_by_cell={}
  for r in self.train:self.train_by_cell.setdefault(r['cell_index'],[]).append(r)
  self.train_ids=np.array(sorted(self.train_by_cell))
 def vectors(self,cp,rows):
  if isinstance(cp,int):a=np.asarray(self.bank[cp][[r['cell_index'] for r in rows]])
  else:a=np.stack([self.bank[int(j)][r['cell_index']] for j,r in zip(cp,rows)])
  return torch.tensor(a,dtype=torch.float32,device='cuda')

def save(model,opt,path,step,best,extra):
 obj=dict(adapter=model.adapter.state_dict(),lora=get_peft_model_state_dict(model.lm),optimizer=opt.state_dict() if opt else None,step=step,best=best,extra=extra,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),mistral_revision=model.asset_revision,run_identity_sha256=sha(BASE/"run_identity.json"))
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)
def load(model,path,opt=None,restore_rng=False):
 z=torch.load(path,map_location='cpu',weights_only=False);assert z['mistral_revision']==model.asset_revision and z['run_identity_sha256']==sha(BASE/'run_identity.json')
 model.adapter.load_state_dict(z['adapter']);set_peft_model_state_dict(model.lm,z['lora'])
 if opt is not None and z['optimizer'] is not None:opt.load_state_dict(z['optimizer'])
 if restore_rng:
  random.setstate(z['python_rng']);np.random.set_state(z['numpy_rng']);torch.set_rng_state(z['torch_rng']);torch.cuda.set_rng_state_all(z['cuda_rng'])
 return z

@torch.no_grad()
def validate(model,data,checkpoints,cell_ids,controls=('correct',),tasks=('cell_type','tissue','genes')):
 model.eval();rows=[r for r in data.val if r['cell_index'] in set(cell_ids) and r['task'] in tasks];out=[]
 for cp in checkpoints:
  for ctrl in controls:
   # Fixed rotation over all selected cells, independent of batch boundaries.
   mapping={c:cell_ids[(j+1)%len(cell_ids)] for j,c in enumerate(cell_ids)}
   losses=[]
   for start in range(0,len(rows),8):
    b=rows[start:start+8];vrows=[dict(r,cell_index=mapping[r['cell_index']]) for r in b] if ctrl=='shuffled' else b
    v=data.vectors(cp,vrows);values=model.loss(b,v,'zero' if ctrl=='zero' else 'correct',True).cpu().tolist()
    losses.extend(values)
   out.append(dict(checkpoint=cp,control=ctrl,nll=float(np.mean(losses)),examples=len(losses)))
 return out

def train(pilot=False):
 assert read(BASE/'outputs/features_complete.json')['status']=='PASS'
 assert read(DATA/'COMPLETE.json')['status']=='PASS'
 if not pilot:assert read(BASE/'outputs/pilot/result.json')['gate_passed'],'Pilot grounding gate failed; full training is blocked.'
 allocation_start=time.monotonic();seed();data=Inputs();print("LOADING_MODEL",flush=True);model=SharedChat();print("MODEL_LOADED",flush=True);name='pilot' if pilot else 'shared';out=BASE/f'outputs/{name}';out.mkdir(exist_ok=True,parents=True)
 cp=PILOT_CHECKPOINTS if pilot else list(range(60));steps=120 if pilot else 2000;warmup=30 if pilot else 200;accum=8;micro=2
 opt=torch.optim.AdamW([{'params':model.adapter.parameters(),'lr':.001},{'params':[p for n,p in model.lm.named_parameters() if p.requires_grad],'lr':.0001}],weight_decay=.01)
 cfg=dict(seed=SEED,pilot=pilot,checkpoint_indices=cp,max_steps=steps,adapter_only_steps=warmup,micro_batch=micro,gradient_accumulation=accum,lora_rank=8,lora_alpha=16,soft_tokens=8,base_model=model.asset_revision,training='uniform checkpoint and cell sampling; uniform factual task within cell',selection='mean validation answer NLL, same selected generator for all checkpoints',fresh_full_run=not pilot)
 write(out/'config.json',cfg)
 start=0;best=float('inf');history=[];latest=out/'latest.pt'
 if latest.exists():
  z=load(model,latest,opt,True);start=z['step'];best=z['best'];history=z['extra'].get('history',[])
  assert z['extra']['config']==cfg
 val_ids=data.subsets['pilot_validation'] if pilot else data.subsets['validation'][:16]
 if not (out/'initial_validation.json').exists():write(out/'initial_validation.json',validate(model,data,cp,val_ids,('correct','shuffled','zero') if pilot else ('correct',)))
 start_time=time.monotonic();seconds_per_update=[];last_metrics=None
 # Leave time for checkpointing + pilot generation; Slurm walltime is the external hard cap.
 time_limit=float(os.environ.get("CHAT_COMPUTE_SECONDS", "2700"))
 for step in range(start,steps):
  if STOP or time.monotonic()-allocation_start>time_limit:break
  t=time.monotonic();model.train();opt.zero_grad(set_to_none=True)
  for n,p in model.lm.named_parameters():
   if 'lora_' in n:p.requires_grad_(step>=warmup)
  fraction=(step+1)/max(1,warmup) if step<warmup else .5*(1+math.cos(math.pi*(step-warmup)/max(1,steps-warmup)))
  opt.param_groups[0]['lr']=.001*fraction;opt.param_groups[1]['lr']=.0001*fraction
  loss_sum=0.
  for _ in range(accum):
   cell_ids=np.random.choice(data.train_ids,micro);batch=[random.choice(data.train_by_cell[int(i)]) for i in cell_ids];cps=np.random.choice(cp,micro);v=data.vectors(cps,batch)
   loss=model.loss(batch,v);assert torch.isfinite(loss);(loss/accum).backward();loss_sum+=float(loss.detach())/accum
  grad=nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);assert torch.isfinite(grad)
  # Verifies the connection from LM loss to cell adapter on the actual training graph.
  if step==start:assert sum(float(p.grad.abs().sum()) for p in model.adapter.parameters() if p.grad is not None)>0
  opt.step();seconds_per_update.append(time.monotonic()-t);current=step+1
  if current%10==0:print('UPDATE',name,current,'loss',loss_sum,'sec',float(np.median(seconds_per_update[-10:])),flush=True)
  if current%25==0 or current==steps or STOP:
   save(model,opt,latest,current,best,dict(config=cfg,history=history))
  check=(current%60==0 if pilot else current%200==0) or current==steps
  if check:
   last_metrics=validate(model,data,cp,val_ids);score=float(np.mean([r['nll'] for r in last_metrics]));history.append(dict(step=current,validation_nll=score,training_loss=loss_sum))
   if score<best:best=score;save(model,None,out/'best.pt',current,best,dict(config=cfg,history=history))
   save(model,opt,latest,current,best,dict(config=cfg,history=history));write(out/'history.json',history)
 else:current=steps
 current=locals().get('current',start)
 save(model,opt,latest,current,best,dict(config=cfg,history=history))
 if current<steps:
  write(out/'SEGMENT.json',dict(status='CHECKPOINTED',updates=current,required=steps))
  print('SEGMENT_CHECKPOINTED',current,flush=True)
  return
 if not (out/'best.pt').exists():
  score=float(np.mean([r['nll'] for r in validate(model,data,cp,val_ids)]));save(model,None,out/'best.pt',current,score,dict(config=cfg,history=history))
 load(model,out/'best.pt');model.eval()
 timing=dict(updates_this_allocation=len(seconds_per_update),median_update_seconds=float(np.median(seconds_per_update)) if seconds_per_update else None,elapsed_seconds=time.monotonic()-start_time,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9,completed_updates=current,max_updates=steps)
 write(out/'timing.json',timing)
 if pilot:
  metrics=validate(model,data,cp,val_ids,('correct','shuffled','zero'));write(out/'final_validation.json',metrics)
  means={c:float(np.mean([r['nll'] for r in metrics if r['control']==c])) for c in ['correct','shuffled','zero']}
  initial=read(out/'initial_validation.json');initial_nll=float(np.mean([r['nll'] for r in initial if r['control']=='correct']))
  gate=current>warmup and means['correct']<initial_nll and means['correct']<means['shuffled'] and means['correct']<means['zero']
  sample=[r for r in data.val if r['cell_index'] in val_ids[:4] and r['task'] in ['cell_type','tissue','genes']];examples=[]
  for c in cp:
   for s in range(0,len(sample),8):
    b=sample[s:s+8];prompts=[dict(r,messages=r['messages'][:-1]) for r in b];answers=model.generate_answers(prompts,data.vectors(c,b))
    examples.extend(dict(checkpoint=c,cell_index=r['cell_index'],task=r['task'],question=r['messages'][0]['content'],expected=r['messages'][-1]['content'],generated=a) for r,a in zip(b,answers))
  write(out/'examples.json',examples)
  def normal(s):return ' '.join(s.lower().strip().strip('.').split())
  factual=[r for r in examples if r['task'] in ['cell_type','tissue']]
  exact=float(np.mean([normal(r['generated'])==normal(r['expected']) for r in factual]))
  gate=gate and exact>0
  write(out/'result.json',dict(status='PASS' if gate else 'GATE_FAILED',gate_passed=bool(gate),initial_correct_nll=initial_nll,final_nll=means,generation_exact_match=exact,timing=timing,scope='Grounding feasibility pilot; manual examples and per-task metrics remain necessary.'))
  print('PILOT GATE',gate,means,flush=True)
  if not gate:raise SystemExit(2)
 else:
  if current<=warmup:
   write(out/'INCOMPLETE.json',dict(status='INCOMPLETE',reason='No joint adapter/LoRA updates completed',updates=current,timing=timing))
   raise SystemExit(2)
  write(out/'COMPLETE.json',dict(status='PASS',selected=str(out/'best.pt'),training_complete=current==steps,updates=current,time_limited=current<steps,timing=timing))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args();train(a.pilot)
