from pathlib import Path
import json,os,sys,copy,time,hashlib
import numpy as np,pandas as pd,torch
from scipy.spatial.distance import cdist
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/W.name
BASE=W.parent/'tahoe_STATE_18drug_3line_20261027';sys.path.insert(0,str(BASE));import core
core.W=W
save=core.save;build=core.build;update=core.update
class PairArrays:
 def __init__(self):self.cache={}
 def __getitem__(self,key):
  if isinstance(key,tuple):pair,rows=key
  else:pair,rows=key,slice(None)
  pair=int(pair)
  if pair not in self.cache:self.cache[pair]=np.load(R/'normalized'/f'p{pair:03d}.npy',mmap_mode='r')
  return self.cache[pair][rows]
class Data:
 batch=core.Data.batch
 predict=core.Data.predict
 def __init__(self,seed):
  self.T=pd.read_csv(W/'conditions.csv');self.G=pd.read_csv(W/'groups.csv');self.li=self.T.line_index.to_numpy();self.di=self.T.drug_index.to_numpy();self.pilot=self.T.pilot.to_numpy()[:400];self.eligible=self.T.eligible.to_numpy()[:400];self.available=np.zeros(400,dtype=int)
  self.available[self.G.pair_id]=self.G.training_cells;self.train=PairArrays();self.ctrl=np.load(R/'controls_SE.npy');self.chem=np.load(W/'chemical.npy');self.cm=np.load(R/'controls_expression.npy',mmap_mode='r').mean(1);self.query=np.random.default_rng(20261027).choice(750,128,replace=False);self.order={int(j):np.random.default_rng(202611100000+seed*1000+int(j)).permutation(self.available[j]) for j in np.flatnonzero(self.eligible)}
  def distance(a):
   v=cdist(a,a);scale=np.median(v[np.triu_indices(len(v),1)]);assert scale>0;return v/scale
  self.dd=distance(self.chem[:20]);self.dc=distance(self.ctrl[:20].mean(1))
 def distances(self,reference):
  return self.dd[self.di[:400]][:,np.unique(self.di[reference])].min(1),self.dc[self.li[:400]][:,np.unique(self.li[reference])].min(1)
 def info(self,model,ids,truth):
  response=self.predict(model,ids).mean(1)-self.cm[self.li[ids]];a=response-response.mean(1,keepdims=True);b=truth-truth.mean(1,keepdims=True);den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);rho=np.divide((a*b).sum(1),den,out=np.zeros(len(a)),where=den>0);return -.5*np.log1p(-np.minimum(rho*rho,1-1e-12))
def checkpoint(path,payload):
 for namespace in ['model','optimizer']:
  def check(x):
   if torch.is_tensor(x):assert torch.isfinite(x).all(),f'nonfinite {namespace}'
   elif isinstance(x,dict):
    for v in x.values():check(v)
   elif isinstance(x,(tuple,list)):
    for v in x:check(v)
  check(payload[namespace])
 tmp=path.with_suffix('.tmp');torch.save(payload,tmp)
 if path.exists():os.replace(path,path.with_name('previous.pt'))
 os.replace(tmp,path)
def snapshot(model,opt,rng,**kw):return dict(model=core.cpu_copy(model.state_dict()) if hasattr(core,'cpu_copy') else copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),rng=copy.deepcopy(rng.bit_generator.state),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),**kw)
def restore(model,opt,rng,ck):
 model.load_state_dict(ck['model']);opt.load_state_dict(copy.deepcopy(ck['optimizer']));rng.bit_generator.state=copy.deepcopy(ck['rng']);torch.set_rng_state(ck['torch_rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu())
def replay(model,opt,d,cnt,rng,updates,new=None,consolidate=False):
 ids=np.flatnonzero(cnt);losses=[]
 for k in range(updates):
  if consolidate:
   lr=1e-5+.5*(1e-4-1e-5)*(1+np.cos(np.pi*k/max(updates-1,1)))
   for g in opt.param_groups:g['lr']=lr
  chosen=rng.choice(ids,8 if new is None else 6,p=cnt[ids]/cnt.sum());rows=[d.order[int(j)][rng.integers(0,cnt[j],128)] for j in chosen]
  if new is not None:
   j,rr=new;chosen=np.r_[j,j,chosen];rows=[rng.choice(rr,128,replace=True),rng.choice(rr,128,replace=True)]+rows
  losses.append(update(model,opt,d,chosen,rows,rng))
 for g in opt.param_groups:g['lr']=1e-4
 return float(np.mean(losses))
def pilot(d,ids,seed,out):
 out.mkdir(parents=True,exist_ok=True);model,opt=build(seed);rng=np.random.default_rng(202611120000+seed);last=out/'latest.pt';start=0;probes=[];cnt=np.zeros(400,dtype=int);cnt[ids]=d.available[ids]
 if last.exists():
  ck=torch.load(last,map_location='cuda',weights_only=False);restore(model,opt,rng,ck);start=ck['updates'];probes=ck['probes']
 if (out/'LOCKED.json').exists():return model,opt
 target=np.stack([np.asarray(d.train[j],dtype=float).mean(0) for j in ids]);probe_rng=np.random.default_rng(44);probe_rows=[probe_rng.choice(d.order[int(j)],128) for j in ids]
 for end in range(start+500,32001,500):
  loss=replay(model,opt,d,cnt,rng,500);pred=d.predict(model,ids);rmse=float(np.sqrt(np.mean((pred.mean(1)-target)**2)));energies=[]
  with torch.inference_mode():
   for off in range(0,len(ids),8):
    ys=torch.tensor(pred[off:off+8],device='cuda');tt=torch.tensor(np.stack([d.train[j,r] for j,r in zip(ids[off:off+8],probe_rows[off:off+8])]),device='cuda');energies.extend(model._compute_distribution_loss(ys,tt).cpu().reshape(-1).tolist())
  probes.append({'updates':end,'loss':loss,'training_energy':float(np.mean(energies)),'training_rmse':rmse});pd.DataFrame(probes).to_csv(out/'training.csv',index=False)
  checkpoint(last,snapshot(model,opt,rng,updates=end,probes=probes));save(out/'progress.json',dict(stage='burnin',updates=end,loss=loss,rmse=rmse,time=time.time(),job=os.environ.get('SLURM_JOB_ID')));print('PILOT',out.name,end,loss,rmse,flush=True)
  if end>=16000 and end%4000==0:
   a=pd.DataFrame(probes[-6:-3]).median();b=pd.DataFrame(probes[-3:]).median();passed=bool(1-b.training_energy/a.training_energy<.01 and 1-b.training_rmse/a.training_rmse<.05 and b.training_rmse<.1)
   save(out/'STOPPING_CHECK.json',dict(updates=end,passed=passed,energy_improvement=float(1-b.training_energy/a.training_energy),rmse_improvement=float(1-b.training_rmse/a.training_rmse),rmse=float(b.training_rmse)))
   if passed:save(out/'LOCKED.json',dict(updates=end,training_cells=int(cnt.sum()),training_only=True));return model,opt
 raise RuntimeError('Burn-in stabilization criterion not met at32000; inspect training diagnostics before proceeding')
