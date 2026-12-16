from pathlib import Path
import os,sys,time,subprocess,shutil,math
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'chat/scripts'))
from chat_common import *
V=W/'inference3'; C=D/'data/conversations'
import importlib.util,resource,signal
pair,stage=sys.argv[1:]
family,enc=pair.rsplit('-',1)
des=read(V/'inputs.json');root=V/pair;root.mkdir(exist_ok=True)
lock=(root/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
import chat60 as m
import torch,numpy as np
start=time.time();m.seed()
assert torch.cuda.device_count()==(2 if family=='llama2' else 1)
for i in range(torch.cuda.device_count()):
 print('DEVICE',i,torch.cuda.get_device_name(i),torch.cuda.get_device_properties(i).total_memory)
 assert torch.cuda.get_device_properties(i).total_memory> (135e9 if family=='llama2' else 78e9)
base=D/'runs'/pair;m.BASE=base;m.DATA=base/'data/conversations'
cfg=read(base/'run_identity.json');data=base/'outputs/shared'
assert sha(data/'best.pt')==des['pairs'][pair] and sha(C/'test.jsonl')==des['test']
if family=='mistral':model=m.SharedChat()
else:
 file=B/'chat/llama2/backend2.py' if family=='llama2' else B/'chat/modern'/('backend_v1.py' if family=='qwen' else 'backend_v2.py')
 spec=importlib.util.spec_from_file_location('native_backend',file);backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
 model=backend.SharedChat(cfg,cfg['asset_dir'])
z=m.load(model,data/'best.pt');model.eval();model.requires_grad_(False);torch.set_grad_enabled(False);assert not any(p.requires_grad for p in model.parameters())
state=m.get_peft_model_state_dict(model.lm)
assert set(state)==set(z['lora']) and all(torch.equal(v.cpu(),z['lora'][k]) for k,v in state.items())
assert all(torch.equal(v.cpu(),z['adapter'][k].cpu()) for k,v in model.adapter.state_dict().items())
step=int(z['step']);del z,state
print('LOADED',pair,step,time.time()-start)
# Store termination indicators, never analysis tokens.
orig=model.lm.generate
diag=[]
def trace(*args,**kw):
 out=orig(*args,**kw)
 for seq in out.tolist():
  raw=model.tokenizer.decode(seq,skip_special_tokens=False) if family=='gpt-oss' else ''
  eos=model.tokenizer.eos_token_id
  n=seq.index(eos)+1 if eos in seq else len(seq)
  diag.append([n,int(n==96),int('<|channel|>final' in raw),int('<|return|>' in raw)])
 return out
model.lm.generate=trace
batch=16 if family=='llama2' else 32
assert stage=='infer'
job=os.environ['SLURM_JOB_ID']
design=sha(V/'inputs.json')
def predict(ids,cp):
 global diag
 diag=[]
 prompts=[dict(messages=[dict(role='user',content=des['prompt'])],task='description',cell_index=i) for i in ids]
 x=np.load(base/f'outputs/aligned/checkpoint_{cp:02d}.npy',mmap_mode='r')[ids]
 assert np.isfinite(x).all()
 with torch.inference_mode():
  ans=model.generate_answers(prompts,torch.tensor(x,dtype=torch.float32,device='cuda'))
 assert len(ans)==len(ids)==len(diag)
 return ans,diag
ids=des['validation_ids'][:batch]
a,t=predict(ids,39)
probe=dict(pair=pair,job=job,ids=ids,design=design,pred=a,diagnostics=t,seconds=time.time()-start,host_kib=resource.getrusage(0).ru_maxrss,peak_GB=[torch.cuda.max_memory_reserved(i)/1e9 for i in range(torch.cuda.device_count())])
write(root/(job+'-probe.json'),probe)
assert read(root/(job+'-probe.json'))==probe
print('VALIDATION',job,sum(bool(x.strip()) for x in a),len(a),probe['peak_GB'],flush=True)
assert any(x.strip() for x in a)
for _ in range(180):
 if (P/'approved.json').exists() and read(P/'approved.json')['design']==design:break
 if (P/'PAUSE').exists() or m.STOP:sys.exit(2)
 time.sleep(4)
else:sys.exit(2)
for cp in range(42):
 dest=root/f'cp{cp:02d}'
 if (dest/'complete.json').exists():
  assert read(dest/'complete.json')['design']==design
  continue
 for i in range(0,des['n'],des['chunk']):
  ids=des['ids'][i:i+des['chunk']];dst=dest/f'{i:05d}.json'
  expected=dict(ids=ids,pair=pair,cp=cp,best=des['pairs'][pair],design=design,n_seed=des['meta'][enc][cp])
  if dst.exists():
   obj=read(dst);assert all(obj[k]==v for k,v in expected.items()) and len(obj['pred'])==len(ids)
   continue
  if m.STOP or (P/'PAUSE').exists() or time.time()-start>int(os.environ['BUDGET']):sys.exit(0)
  ans=[];stats=[];tick=time.time()
  for j in range(0,len(ids),batch):
   a,t=predict(ids[j:j+batch],cp);ans.extend(a);stats.extend(t)
  obj=dict(**expected,pred=ans,diagnostics=stats,job=job)
  write(dst,obj);assert read(dst)==obj
  print('SAVED',cp,i+len(ids),time.time()-tick,sum(not x.strip() for x in ans),flush=True)
  proof=root/(job+'-first.json')
  if not proof.exists():
   assert any(x.strip() for x in ans)
   write(proof,dict(path=str(dst),sha=sha(dst),job=job,design=design))
 write(dest/'complete.json',dict(pair=pair,cp=cp,n=10000,design=design))
write(root/'generated.json',dict(status='PASS',pair=pair,n=420000,design=design))
