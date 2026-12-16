import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from chat_common import *
import sys,importlib.util,gc,time,random
family,enc,stage=sys.argv[1:];out=D/'runs/llama2-geneformer'
assert (family,enc)==('llama','geneformer')
assert read(D/f'{family}_READY.json')['status']=='PASS'
lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert read(D/f'{enc}_READY.json')['status']=='PASS'
cfg=read(out/'run_identity.json');assert cfg['plan_sha256']==sha(B/'PLAN.json') and cfg['cohort_sha256']==sha(W/'data/cohort/cells.parquet')
spec=importlib.util.spec_from_file_location('chat',B/'chat/scripts/chat60.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.BASE=out;m.DATA=out/'data/conversations'
spec=importlib.util.spec_from_file_location('native_backend',B/'chat/llama2gf'/('backend2.py' if family=='llama' else 'backend_v2.py' if family in ('phi','gpt-oss') else 'backend_v1.py'));backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend)
m.SharedChat=lambda:backend.SharedChat(cfg,cfg['asset_dir'])
import torch
assert torch.cuda.device_count()==2 and all('H200' in torch.cuda.get_device_name(i) for i in range(2))
print('DEVICE',torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory,flush=True)
if stage=='pilot' and not (out/'RESUME_CHECK.json').exists():
 m.seed();data=m.Inputs();model=m.SharedChat();model.train();rows=[r for r in data.val if r['cell_index'] in data.subsets['pilot_validation']][:2]
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0001)
 loss=model.loss(rows,data.vectors(0,rows));assert torch.isfinite(loss);loss.backward()
 assert all(p.grad is None for n,p in model.lm.named_parameters() if 'lora_' not in n)
 assert sum(float(p.grad.abs().sum()) for p in model.adapter.parameters() if p.grad is not None)>0
 assert sum(float(p.grad.abs().sum()) for n,p in model.lm.named_parameters() if 'lora_' in n and p.grad is not None)>0
 if family=='llama':
  gradients={str(i):sum(float(p.grad.abs().sum()) for n,p in model.lm.named_parameters() if 'lora_' in n and p.device.index==i and p.grad is not None) for i in range(2)}
  assert all(0<x<float("inf") for x in gradients.values()),gradients
  write(out/'MULTIGPU_GRADIENTS.json',dict(status='PASS',gradients=gradients))
 opt.step();path=out/'diagnostic_resume.pt';m.save(model,opt,path,1,float(loss),{})
 assert opt.state_dict()['state'];expected=[random.random(),float(m.np.random.random()),float(torch.rand(())),[float(torch.rand((),device=f'cuda:{i}')) for i in range(2)]]
 # Mutate model/optimizer through an additional real update before restoration.
 opt.zero_grad();second=model.loss(rows,data.vectors(0,rows));second.backward();opt.step();z=m.load(model,path,opt,True)
 actual=[random.random(),float(m.np.random.random()),float(torch.rand(())),[float(torch.rand((),device=f'cuda:{i}')) for i in range(2)]];assert expected==actual
 def equal(a,b):
  if isinstance(a,torch.Tensor):return torch.equal(a.cpu(),b.cpu())
  if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
  if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
  return a==b
 assert equal(model.adapter.state_dict(),z['adapter']) and equal(m.get_peft_model_state_dict(model.lm),z['lora']) and equal(opt.state_dict(),z['optimizer'])
 write(out/'RESUME_CHECK.json',dict(status='PASS',nonempty_optimizer=True,adapter_lora_optimizer_rng_exact_restore=True,finite_loss=float(loss),peak_reserved_gb=[torch.cuda.max_memory_reserved(i)/1e9 for i in range(2)],host_peak_kib=__import__("resource").getrusage(0).ru_maxrss,device=torch.cuda.get_device_name()))
 print('RESUME_CHECK_PASS',flush=True)
 del model,data,opt,loss,second,z;gc.collect();torch.cuda.empty_cache();path.unlink()
assert read(out/'RESUME_CHECK.json')['status']=='PASS'
m.train(stage=='pilot')
