"""03: validation-selected PRnet burn-in and all-cell refit. 04: 20 trajectories.
05: measured gains/distances only. CPU-only; no regression/scaling-law fit.
"""
from pathlib import Path
import os,json,time,copy,fcntl,sys,hashlib
import numpy as np,pandas as pd,torch
from models import Adapter,configure
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112');D=H.parent/'02_simulation_design/design';S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1');PR=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1')
configure();torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
def save(p,o):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(o,indent=2));os.replace(q,p)
def ckpt(p,o):
 q=p.with_suffix('.tmp');torch.save(o,q);os.replace(q,p)
def state(a,d,**kw):return dict(model=copy.deepcopy(a.model.state_dict()),optimizer=copy.deepcopy(a.opts[0].state_dict()),rng=torch.get_rng_state(),data_rng=d.gen.get_state(),**kw)
def restore(a,d,s):
 a.model.load_state_dict(s['model']);a.opts[0].load_state_dict(copy.deepcopy(s['optimizer']));torch.set_rng_state(s['rng']);d.gen.set_state(s['data_rng'])
def load(p):return torch.load(str(p),map_location='cpu',weights_only=False)
class Data:
 def __init__(self,bid):
  self.bid=bid;self.seed=0;rec=pd.read_csv(D/'burnins.csv').set_index('burn_id').loc[bid];self.model_seed=int(rec.model_seed);self.shuffle_seed=int(rec.training_shuffle_seed)
  z=np.load(PR/'prepared/panel.npz');self.li=torch.tensor(z['line']);self.di=torch.tensor(z['drug']);self.ctrl=torch.tensor(np.load(PR/'prepared/controls.npy'));self.cm=self.ctrl.mean(1);self.chem=torch.tensor(np.load(PR/'prepared/chemical.npy'));self.query=np.random.default_rng(20261027).choice(750,128,False);self.gen=torch.Generator().manual_seed(self.shuffle_seed)
  bm=pd.read_csv(D/'burnin_combinations.csv');self.ids=bm[bm.burn_id==bid].pair_id.to_numpy();arrays=[np.load(R/'cells'/f'p{j:03d}.npy') for j in self.ids];self.n0=sum(map(len,arrays));self.x=torch.empty((self.n0+8400,1977));self.x[:self.n0]=torch.tensor(np.concatenate(arrays));self.pairs=torch.empty(self.n0+8400,dtype=torch.long);self.pairs[:self.n0]=torch.tensor(np.concatenate([np.full(len(a),j) for j,a in zip(self.ids,arrays)]));self.n=self.n0
  self.all=torch.arange(self.n0);mask=np.zeros(self.n0,bool);start=0
  for j,a in zip(self.ids,arrays):
   v=np.random.default_rng(self.shuffle_seed+int(j)).permutation(len(a))[:max(1,int(len(a)*.1))];mask[start+v]=True;start+=len(a)
  self.val=torch.tensor(np.flatnonzero(mask));self.train=torch.tensor(np.flatnonzero(~mask));self.valtruth=np.stack([self.x[self.val[self.pairs[self.val]==j]].numpy().mean(0) for j in self.ids]);self.truth=np.load(S/'reference.npz')['means']
  ctrl=np.load(S/'controls_SE.npy',mmap_mode='r')[:20].mean(1);chem=self.chem.numpy();self.cs=ctrl/np.linalg.norm(ctrl,axis=1,keepdims=True);self.ds=chem/np.linalg.norm(chem,axis=1,keepdims=True)
  knownl=np.isin(self.li.numpy(),np.unique(self.li[self.ids]));knownd=np.isin(self.di.numpy(),np.unique(self.di[self.ids]));self.groups={'old_old':knownl&knownd,'old_new':knownl&~knownd,'new_old':~knownl&knownd,'new_new':~knownl&~knownd}
 def batch(self,indices=None,adapt=False):
  def sample(n,k):return torch.randint(n,(k,),generator=self.gen)
  ti=indices if indices is not None else (torch.cat([sample(100,96)+self.n-100,sample(self.n-100,288)]) if adapt else sample(self.n,384))
  cl=torch.randint(20,(128,),generator=self.gen);cr=torch.randint(750,(128,),generator=self.gen);p=self.pairs[ti]
  return dict(x=torch.cat([self.x[ti],self.ctrl[cl,cr]]),line=torch.cat([self.li[p],cl]),drug=torch.cat([self.di[p],torch.full((128,),60,dtype=torch.long)]))
def score(a,d,validation=False):
 rng=torch.get_rng_state();dr=d.gen.get_state();mode=a.model.training
 try:
  ids=d.ids if validation else np.arange(1200);pred=a.predict(ids,128).numpy().astype(float);truth=(d.valtruth if validation else d.truth).astype(float);cm=d.cm[d.li[ids]].numpy();x=pred-cm;y=truth-cm;x-=x.mean(1,keepdims=True);y-=y.mean(1,keepdims=True);den=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1);rho=np.divide((x*y).sum(1),den,out=np.zeros(len(ids)),where=den>0);info=-.5*np.log1p(-np.clip(rho,0,1-1e-12)**2);mse=((pred-truth)**2).mean(1);out=dict(information=float(info.mean()),rmse=float(np.sqrt(mse.mean())),pearson=float(rho.mean()))
  if not validation:
   for k,v in d.groups.items():out['I_'+k]=float(info[v].mean())
  assert all(np.isfinite(list(out.values())))
  return out,rho
 finally:torch.set_rng_state(rng);d.gen.set_state(dr);a.model.train(mode)
def epoch(a,d,idx,e):
 order=idx[torch.randperm(len(idx),generator=d.gen)];loss=[]
 for start in range(0,len(order),384):loss.append(a.step(d.batch(order[start:start+384]),start,1. if e<=10 else .1))
 return float(np.mean(loss)),len(loss)
def train(bid,out):
 d=Data(bid);a=Adapter('prnet',d);sel=out/'selection.pt';best=float('inf');bad=0;history=[];start=1;best_epoch=0
 if sel.exists():
  s=load(sel);restore(a,d,s);history=s['history'];best=s['best'];bad=s['bad'];best_epoch=s['best_epoch'];start=s['epoch']+1
 for e in range(start,601):
  loss,updates=epoch(a,d,d.train,e);met,_=score(a,d,True);improved=met['rmse']<best-1e-5
  if improved:best=met['rmse'];best_epoch=e;bad=0
  else:bad+=1
  history.append(dict(epoch=e,loss=loss,updates=updates,**met));ckpt(sel,state(a,d,epoch=e,best=best,bad=bad,best_epoch=best_epoch,history=history));save(out/'progress.json',dict(phase='validation_selection',epoch=e,loss=loss,validation_rmse=met['rmse'],best_epoch=best_epoch,time=time.time()));print(bid,'SELECT',e,loss,met['rmse'],flush=True)
  if e>=20 and bad>=8:break
 assert bad>=8,'Validation has not plateaued by 600 epochs; review before extension'
 # Reinitialize, then use every non-evaluation pilot cell for the selected epoch count.
 d=Data(bid);a=Adapter('prnet',d);refit=out/'refit.pt';start=1
 if refit.exists():s=load(refit);restore(a,d,s);start=s['epoch']+1
 for e in range(start,best_epoch+1):
  loss,updates=epoch(a,d,d.all,e);ckpt(refit,state(a,d,epoch=e,selected_epochs=best_epoch));save(out/'progress.json',dict(phase='all_cell_refit',epoch=e,target=best_epoch,loss=loss,time=time.time()));print(bid,'REFIT',e,loss,flush=True)
 met,rho=score(a,d);ckpt(out/'pilot.pt',state(a,d,selected_epochs=best_epoch,n=d.n0,baseline=met));np.save(out/'baseline_rho.npy',rho);save(out/'PILOT_COMPLETE.json',dict(cells=d.n0,selected_epochs=best_epoch,baseline=met,time=time.time()));return d,a

def distances(d,target,fixed=False):
 p=d.pairs[:d.n0 if fixed else d.n].numpy();counts=np.bincount(p,minlength=1200);lc=np.bincount(d.li.numpy(),weights=counts,minlength=20);dc=np.bincount(d.di.numpy(),weights=counts,minlength=60);li=d.li[target].numpy();di=d.di[target].numpy();return float(1-(d.cs[li]@d.cs.T@lc/lc.sum()).mean()),float(1-(d.ds[di]@d.ds.T@dc/dc.sum()).mean())
def simulate(bid,out,d,a,tid,members,pilot):
 dest=out/'trajectories'/tid;dest.mkdir(parents=True,exist_ok=True);lock=(dest/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (dest/'COMPLETE.json').exists():return
 restore(a,d,pilot);d.n=d.n0;reference=members is None
 if not reference:
  stream=[];ledgers=[]
  for r in members.itertuples():
   x=np.load(R/'cells'/f'p{r.pair_id:03d}.npy',mmap_mode='r');rows=np.random.default_rng(int(r.cell_order_seed)).permutation(len(x))[:840];assert len(set(rows))==840;stream.append(np.asarray(x[rows]).reshape(84,10,1977));u=pd.read_parquet(R/'cells'/f'p{r.pair_id:03d}.parquet').cell_uid.to_numpy()[rows];ledgers.append(pd.DataFrame(dict(step=np.repeat(np.arange(1,85),10),pair_id=r.pair_id,source_sorted_row=rows,cell_uid=u)))
  stream=np.concatenate(stream,axis=1).reshape(8400,1977);pairs=np.tile(np.repeat(members.pair_id.to_numpy(),10),84);d.x[d.n0:]=torch.tensor(stream);d.pairs[d.n0:]=torch.tensor(pairs);ledger=pd.concat(ledgers,ignore_index=True);assert ledger.cell_uid.is_unique;ledger.to_parquet(dest/'acquisitions.parquet',index=False)
 curves=[dict(step=0,added_cells=0,**pilot['baseline'])];rhos=[np.load(out/'baseline_rho.npy')];start=1
 if (dest/'latest.pt').exists():
  s=load(dest/'latest.pt');restore(a,d,s);curves=s['curves'];rhos=s['rhos'];start=s['step']+1;d.n=d.n0 if reference else d.n0+s['step']*100
 for step in range(start,85):
  if not reference:
   target=members.pair_id.to_numpy();cd,dd=distances(d,target);cp,dp=distances(d,target,True);d.n=d.n0+step*100
  losses=[]
  for u in range(110):
   factor=.1 if u<10 else .1*(.1+.9*(1+np.cos(np.pi*(u-10)/99))/2);losses.append(a.step(d.batch(adapt=(u<10 and not reference)),u,factor))
  met,rho=score(a,d);row=dict(step=step,added_cells=0 if reference else step*100,delta_I=met['information']-curves[-1]['information'],loss=float(np.mean(losses)),**met)
  if not reference:row.update(cell_distance=cd,drug_distance=dd,cell_distance_to_pilot=cp,drug_distance_to_pilot=dp)
  curves.append(row);rhos.append(rho)
  if step%5==0 or step==84:ckpt(dest/'latest.pt',state(a,d,step=step,curves=curves,rhos=rhos));pd.DataFrame(curves).to_csv(dest/'curves.csv',index=False)
  save(out/'progress.json',dict(phase='simulation',trajectory=tid,step=step,loss=row['loss'],time=time.time()));print(bid,tid,step,row['loss'],flush=True)
 np.save(dest/'per_condition_rho.npy',np.stack(rhos));save(dest/'COMPLETE.json',dict(steps=84,reference=reference,final=curves[-1],time=time.time()))

def smoke():
 out=R/'smoke';out.mkdir(exist_ok=True);d=Data('B01');a=Adapter('prnet',d)
 for i in range(3):a.step(d.batch(d.train[:384]),i)
 members=pd.read_csv(D/'trajectory_combinations.csv');members=members[members.trajectory_id=='B01_T01'];target=members.pair_id.to_numpy();cd,dd=distances(d,target);assert np.isfinite([cd,dd]).all()
 for k,r in enumerate(members.itertuples()):
  x=np.load(R/'cells'/f'p{r.pair_id:03d}.npy',mmap_mode='r');d.x[d.n0+k*10:d.n0+(k+1)*10]=torch.tensor(np.asarray(x[:10]));d.pairs[d.n0+k*10:d.n0+(k+1)*10]=int(r.pair_id)
 d.n=d.n0+100
 a.step(d.batch(adapt=True),3,.1)
 s=state(a,d);loss1=a.step(d.batch(d.train[384:768]),4);expected=state(a,d);restore(a,d,s);score(a,d);ckpt(out/'state.pt',state(a,d));restore(a,d,load(out/'state.pt'));loss2=a.step(d.batch(d.train[384:768]),4);actual=state(a,d)
 def same(x,y):
  if torch.is_tensor(x):assert torch.equal(x,y)
  elif isinstance(x,dict):
   assert x.keys()==y.keys()
   for k in x:same(x[k],y[k])
  elif isinstance(x,list):
   for i,j in zip(x,y):same(i,j)
  else:assert x==y
 same(expected,actual);assert loss1==loss2;t=time.time()
 for i in range(110):a.step(d.batch(d.train[:384]),i,.1)
 cycle=time.time()-t;t=time.time();met,_=score(a,d);evaluation=time.time()-t
 save(R/'CPU_SMOKE.json',dict(passed=True,nonempty_adam_exact_resume=True,loss=loss2,cycle_seconds=cycle,evaluation_seconds=evaluation,baseline=met,threads=torch.get_num_threads()));print('SMOKE_PASSED',cycle,evaluation,flush=True)
if __name__=='__main__':
 assert (R/'CELLS_READY.json').exists()
 if sys.argv[1]=='smoke':smoke();sys.exit()
 assert json.loads((R/'CPU_SMOKE.json').read_text())['passed']
 bid=f'B{int(sys.argv[1]):02d}';out=R/'burnins'/bid;out.mkdir(parents=True,exist_ok=True);lock=(out/'lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if not (out/'pilot.pt').exists():d,a=train(bid,out)
 else:d=Data(bid);a=Adapter('prnet',d)
 pilot=load(out/'pilot.pt');allm=pd.read_csv(D/'trajectory_combinations.csv');allm=allm[allm.burn_id==bid]
 simulate(bid,out,d,a,bid+'_pilot_only',None,pilot)
 for tid,m in allm.groupby('trajectory_id',sort=True):simulate(bid,out,d,a,tid,m,pilot)
 save(out/'COMPLETE.json',dict(burn_id=bid,trajectories=20,pilot_only_reference=1,post_simulation_fit=False,time=time.time()))
