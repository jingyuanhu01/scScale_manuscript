from pathlib import Path
import os,sys,json,time,copy,fcntl,hashlib
import numpy as np,torch,pandas as pd
H=Path(__file__).resolve().parent;cfg=json.loads((H/'MANIFEST.json').read_text());R=Path(cfg['output']);name=sys.argv[1];O=R/name;O.mkdir(exist_ok=True)
lock=(O/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert (R/'INPUTS_VERIFIED.json').exists()
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
def save(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));os.replace(q,p)
def ckpt(p,x):
 q=p.with_suffix('.tmp');torch.save(x,q);os.replace(q,p)
class Data:
 def __init__(self):
  self.x=torch.from_numpy(np.load(R/'pilot_expression.npy'));self.pairs=torch.from_numpy(np.load(R/'pilot_pair_ids.npy'));self.li=torch.from_numpy(np.load(R/'line_index.npy'));self.di=torch.from_numpy(np.load(R/'drug_index.npy'));self.ctrl=torch.from_numpy(np.load(R/'controls_expression.npy'));self.chem=torch.from_numpy(np.load(R/'chemical.npy'));self.se=torch.from_numpy(np.load(R/'controls_SE.npy'));self.seed=0;self.model_seed=cfg['seed'];self.gen=torch.Generator().manual_seed(cfg['seed']+1);self.query=np.random.default_rng(20261027).choice(750,128,False)
d=Data();ids=np.unique(d.pairs.numpy());pair_rows={int(j):np.flatnonzero(d.pairs.numpy()==j) for j in ids}
if name=='PRnet':
 from prnet_models import Adapter
 a=Adapter('prnet',d);model=a.model;opt=a.opts[0]
else:
 base=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1');sys.path.insert(0,str(base/'runtime_overlay'));sys.path.insert(0,str(base/'vendor'))
 from state.tx.models.state_transition import StateTransitionPerturbationModel
 model=StateTransitionPerturbationModel(**json.loads((H/'architecture.json').read_text()));model.relu=torch.nn.Softplus();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
def snapshot(**kw):return dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),torch_rng=torch.get_rng_state(),data_rng=d.gen.get_state(),numpy_rng=copy.deepcopy(rng.bit_generator.state),**kw)
def restore(s):
 model.load_state_dict(s['model']);opt.load_state_dict(copy.deepcopy(s['optimizer']));torch.set_rng_state(s['torch_rng']);d.gen.set_state(s['data_rng']);rng.bit_generator.state=copy.deepcopy(s['numpy_rng'])
def same(x,y):
 if torch.is_tensor(x):assert torch.equal(x,y)
 elif isinstance(x,np.ndarray):assert np.array_equal(x,y)
 elif isinstance(x,dict):
  assert x.keys()==y.keys()
  for k in x:same(x[k],y[k])
 elif isinstance(x,(list,tuple)):
  assert len(x)==len(y)
  for u,v in zip(x,y):same(u,v)
 else:assert x==y

def step(item,epoch):
 model.train()
 if name=='PRnet':
  ix=torch.as_tensor(item);p=d.pairs[ix];cl=torch.randint(20,(128,),generator=d.gen);cr=torch.randint(750,(128,),generator=d.gen)
  b=dict(x=torch.cat([d.x[ix],d.ctrl[cl,cr]]),line=torch.cat([d.li[p],cl]),drug=torch.cat([d.di[p],torch.full((128,),60,dtype=torch.long)]))
  return a.step(b,0,1. if epoch<=10 else .1)
 js=np.array([j for j,rr in item]);ix=np.stack([rr for j,rr in item]);li=d.li[js];di=d.di[js];cr=torch.randint(750,(len(item),128),generator=d.gen)
 b=dict(ctrl_cell_emb=d.se[li[:,None],cr].reshape(-1,2048),pert_emb=d.chem[di].repeat_interleave(128,0));target=d.x[torch.from_numpy(ix)]
 opt.zero_grad(set_to_none=True)
 with torch.autocast('cpu',dtype=torch.bfloat16):pred=model(b)
 loss=model._compute_distribution_loss(pred.float().reshape(len(item),128,1977),target).mean();assert torch.isfinite(loss)
 loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10,error_if_nonfinite=True);opt.step();return float(loss.detach())
def plan():
 if name=='PRnet':
  order=rng.permutation(len(d.x));return [order[k:k+384] for k in range(0,len(order),384)]
 blocks=[]
 for j,rr in pair_rows.items():
  order=rng.permutation(rr)
  for k in range(0,len(order),128):
   chunk=order[k:k+128]
   if len(chunk)<128:chunk=np.r_[chunk,rng.choice(rr,128-len(chunk),replace=True)]
   blocks.append((j,chunk))
 order=rng.permutation(len(blocks));blocks=[blocks[k] for k in order];return [blocks[k:k+8] for k in range(0,len(blocks),8)]
@torch.inference_mode()
def probe():
 model.eval();pred=[]
 if name=='PRnet':pred=a.predict(ids).numpy()
 else:
  for k in range(0,len(ids),8):
   js=ids[k:k+8];li=d.li[js];di=d.di[js];b=dict(ctrl_cell_emb=d.se[li][:,d.query].reshape(-1,2048),pert_emb=d.chem[di].repeat_interleave(128,0))
   with torch.autocast('cpu',dtype=torch.bfloat16):y=model(b)
   pred.append(y.float().reshape(len(js),128,1977).mean(1).numpy())
  pred=np.concatenate(pred)
 truth=np.stack([d.x[rr].mean(0).numpy() for rr in pair_rows.values()]);assert np.isfinite(pred).all()
 return float(np.sqrt(np.mean((pred-truth)**2)))
print('LOADED',name,len(d.x),'parameters',sum(p.numel() for p in model.parameters()),flush=True)
initial=snapshot();batch=plan()[0];step(batch,1);s=snapshot();loss1=step(batch,1);expected=snapshot();restore(s);ckpt(O/'smoke_state.pt',snapshot());restore(torch.load(O/'smoke_state.pt',weights_only=False));loss2=step(batch,1);same(expected,snapshot());assert loss1==loss2
restore(initial);timings={}
for threads in [2,4,8,16]:
 torch.set_num_threads(threads);restore(initial)
 for _ in range(2):step(batch,1)
 ts=[]
 for _ in range(6):
  start=time.monotonic();step(batch,1);ts.append(time.monotonic()-start)
 timings[str(threads)]=float(np.median(ts))
threads=int(min(timings,key=timings.get));torch.set_num_threads(threads);restore(initial)
save(O/'CPU_SMOKE.json',dict(exact_resume=True,finite_loss=loss2,seconds_per_update=timings,selected_threads=threads,allocated_cpus=int(os.environ.get('SLURM_CPUS_PER_TASK',16)),device='cpu',torch=torch.__version__,job=os.environ.get('SLURM_JOB_ID')))
print('SMOKE',name,timings,'selected',threads,flush=True)
updates=0;history=[];epoch=1;position=0;current_plan=None
if (O/'latest.pt').exists():
 s=torch.load(O/'latest.pt',weights_only=False);restore(s);epoch=s['epoch'];position=s['position'];current_plan=s['plan'];updates=s['updates'];history=s['history']
else:
 baseline=probe();save(O/'BASELINE_TRAINING.json',dict(training_rmse=baseline,test_used=False))
start=time.monotonic()
for e in range(epoch,41):
 if current_plan is None:current_plan=plan();position=0
 losses=[]
 for k in range(position,len(current_plan)):
  value=step(current_plan[k],e);assert np.isfinite(value);losses.append(value);updates+=1
  if updates%100==0:
   save(O/'PROGRESS.json',dict(state='training',epoch=e,epoch_update=k+1,epoch_updates=len(current_plan),updates=updates,loss=value,threads=threads,time=time.time(),job=os.environ.get('SLURM_JOB_ID')));print('TRAIN',name,e,updates,value,flush=True)
  if updates%500==0:ckpt(O/'latest.pt',snapshot(epoch=e,position=k+1,plan=current_plan,updates=updates,history=history))
 rmse=probe();rec=dict(epoch=e,updates=updates,loss=float(np.mean(losses)) if losses else None,training_rmse=rmse,elapsed_seconds=time.monotonic()-start);history.append(rec);pd.DataFrame(history).to_csv(O/'training.csv',index=False)
 ckpt(O/'latest.pt',snapshot(epoch=e+1,position=0,plan=None,updates=updates,history=history));save(O/'PROGRESS.json',dict(state='training',**rec,threads=threads,time=time.time()));print('EPOCH',name,rec,flush=True);current_plan=None;position=0
for p in model.state_dict().values():assert torch.isfinite(p).all()
ckpt(O/'pilot.pt',snapshot(epochs=40,updates=updates,history=history,training_cells=len(d.x),split_sha256=json.loads((R/'INPUTS_VERIFIED.json').read_text())['split_sha256'],model_name=name))
save(O/'COMPLETE.json',dict(status='completed_fixed_training_schedule',epochs=40,updates=updates,training_cells=len(d.x),final_training_rmse=history[-1]['training_rmse'],training_loss=history[-1]['loss'],checkpoint_sha256=hashlib.sha256((O/'pilot.pt').read_bytes()).hexdigest(),test_responses_used=False,acquisition_run=False,threads=threads,time=time.time(),job=os.environ.get('SLURM_JOB_ID')))
print('COMPLETE',name,flush=True)
