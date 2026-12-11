from pathlib import Path
import numpy as np,pandas as pd,json,sys
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
W=Path(__file__).parent;T=np.load(W/'targets.npz');Y=T['Y'];Z=T['Z'];X=T['X'];C=T['C'];V=T['V'];ctx=T['context'];li=np.repeat(np.arange(20),20);di=np.tile(np.arange(20),20);panel=json.loads((W/'PANEL.json').read_text());drugs=sorted(panel['drugs']);moas=[panel['mechanisms'][d] for d in drugs];cats=sorted(set(moas));meta=np.eye(len(cats))[[cats.index(x) for x in moas]];context=ctx/np.sqrt(np.mean((ctx**2).sum(1)));pilotF=np.c_[context[li],meta[di]];pilotdist=cdist(pilotF,pilotF,'sqeuclidean');seedindex=int(sys.argv[1]);rng=np.random.default_rng(20261025+seedindex);anchorline=int(rng.integers(20));anchordrug=int(rng.integers(20));cross=np.flatnonzero((li==anchorline)|(di==anchordrug)).tolist()
def makepilot(diverse):
 selected=[]
 for k in range(39):
  rest=np.setdiff1d(np.arange(400),selected);counts=np.bincount(li[selected],minlength=20)[li[rest]]+np.bincount(di[selected],minlength=20)[di[rest]];missing=(~np.isin(li[rest],li[selected])).astype(int)+(~np.isin(di[rest],di[selected])).astype(int)
  if missing.max()>0:rest=rest[missing==missing.max()];counts=np.bincount(li[selected],minlength=20)[li[rest]]+np.bincount(di[selected],minlength=20)[di[rest]]
  if diverse and selected:score=pilotdist[np.ix_(rest,selected)].min(1)
  else:score=-counts.astype(float)
  chosen=int(rng.choice(rest[np.isclose(score,score.max(),rtol=0,atol=1e-12)]));selected.append(chosen)
 assert len(set(li[selected]))==len(set(di[selected]))==20
 return selected
pilots={'Cross':cross,'Balanced':makepilot(False),'Diverse':makepilot(True)};used=set(sum(pilots.values(),[]));test=[]
for l in range(20):
 avail=[i for i in range(l*20,l*20+20) if i not in used]
 # The cross anchor line has no unseen combinations; sample globally below instead.
 test.extend(avail)
test=rng.choice(test,80,replace=False).tolist();assert not set(test)&used
(W/f'audit_design_seed{seedindex}.json').write_text(json.dumps({'pilots':pilots,'test':test,'anchor_line':anchorline,'anchor_drug':anchordrug},indent=2))
methods=['Random','Balanced','Biological coverage','Model disagreement','Response strength','Interaction discovery','Balanced biological','Representative coverage','DPP diversity','Exploration mixture','Hindsight diagnostic']
def fit(train,alpha):
 xx=X[train];zz=Z[0,train];xm=xx.mean(0);ym=zz.mean(0);beta=np.linalg.solve((xx-xm).T@(xx-xm)+alpha*np.eye(25),(xx-xm).T@(zz-ym));return (X-xm)@beta+ym

def metrics(pred,test,plate):
 truth=Y[plate,test];ztrue=Z[plate,test];pg=pred@V;err=pg-truth;aa=pg-pg.mean(1,keepdims=True);bb=truth-truth.mean(1,keepdims=True);pear=np.mean(np.sum(aa*bb,axis=1)/np.maximum(np.linalg.norm(aa,axis=1)*np.linalg.norm(bb,axis=1),1e-12));sw=np.sqrt(np.maximum(0,T['const'][plate,test]+2*(pred*T['b'][plate,test]).sum(1)+np.einsum('ij,jk,ik->i',pred,T['Q'],pred)).mean());mask=T['sig'][plate,test];direction=np.nanmean(np.divide(((np.sign(pg)==np.sign(truth))*mask).sum(1),mask.sum(1),out=np.full(len(test),np.nan),where=mask.sum(1)>0));pr=np.argsort(-abs(pg),axis=1)[:,:100];tr=np.argsort(np.argsort(-abs(truth),axis=1),axis=1);top=np.take_along_axis(tr,pr,axis=1)<100
 return dict(gene_RMSE=np.sqrt(np.mean(err**2)),latent_RMSE=np.sqrt(np.mean((pred-ztrue)**2)),population_SW2=sw,gene_Pearson=pear,DE_direction_accuracy=direction,top100_overlap=top.mean())
rawY=Y.copy();rawZ=Z.copy();OUT=W/'masked_audit';OUT.mkdir(exist_ok=True);rows=[];orders=[];checks=[]
for design,pilot in pilots.items():
 Y[:]=rawY;Z[:]=rawZ
 pool=np.array(sorted(set(range(400))-set(pilot)-set(test)));assert len(pool)==281
 cvs=[]
 for a in np.logspace(-3,3,7):cvs.append(np.mean([np.mean((fit([i for i in pilot if i!=h],a)[h]-Z[0,h])**2) for h in pilot]))
 alpha=float(np.logspace(-3,3,7)[np.argmin(cvs)]);base=fit(pilot,alpha);full=fit(pilot+pool.tolist(),alpha)
 base_metrics={p:metrics(base[test],test,p) for p in [0,1]};full_metrics={p:metrics(full[test],test,p) for p in [0,1]}
 drugvec=np.array([Z[0,[i for i in pilot if di[i]==d]].mean(0) for d in range(20)]);drugvec/=max(np.sqrt(np.mean((drugvec**2).sum(1))),1e-12);F=np.c_[context[li],drugvec[di]];dist=cdist(F,F,'sqeuclidean');sim=np.exp(-dist/2)
 for method in methods:
  if method=='Hindsight diagnostic':continue
  for draw in range(10 if method=='Random' else 1):
   rs=np.random.default_rng(20261025+seedindex*100+draw);train=list(pilot);rest=pool.tolist();picked=[]
   for k in range(101):
    Y[:]=rawY;Z[:]=rawZ;hidden=np.setdiff1d(np.arange(400),train);Y[0,hidden]=np.nan;Z[0,hidden]=np.nan
    pred=fit(train,alpha)
    if k in [0,1,2,3,5,10,15,20,30,40,60,80,100]:
     for plate in [0,1]:
      vals=metrics(pred[test],test,plate);bm=base_metrics[plate];fm=full_metrics[plate]
      rows.append(dict(seed=seedindex,design=design,method=method,draw=draw,added_cells=k*1000,plate=['plate6','plate14'][plate],alpha=alpha,**vals,**{'relative_'+m:vals[m]/bm[m] for m in ['gene_RMSE','latent_RMSE','population_SW2']},**{'full_pool_'+m:v for m,v in fm.items()}))
    if k==100:break
    p=np.array(rest);counts=np.bincount(li[train],minlength=20)[li[p]]+np.bincount(di[train],minlength=20)[di[p]];nov=dist[np.ix_(p,train)].min(1)
    if method=='Random' or (method=='Exploration mixture' and rs.random()<.2):chosen=int(rs.choice(p))
    else:
     if method=='Balanced':score=-counts.astype(float)
     elif method=='Biological coverage':score=nov
     elif method in ['Balanced biological','Exploration mixture']:score=np.where(counts==counts.min(),nov,-np.inf)
     elif method=='Response strength':score=np.linalg.norm(pred[p],axis=1)
     elif method=='Interaction discovery':
      score=np.array([np.min(np.linalg.norm(context[li[i]]-context[li[[j for j in pilot if di[j]==di[i]]]],axis=1))*np.linalg.norm(drugvec[di[i]]) for i in p])
     elif method=='Representative coverage':
      current=sim[np.ix_(pool,train)].max(1);score=np.maximum(sim[np.ix_(pool,p)]-current[:,None],0).sum(0)
     elif method=='DPP diversity':
      K=sim[np.ix_(train,train)]+.1*np.eye(len(train));crossK=sim[np.ix_(train,p)];score=1-np.sum(crossK*np.linalg.solve(K,crossK),axis=0)
     elif method=='Hindsight diagnostic':
      # Greedy outcome-informed improvement on the SAME test labels: diagnostic only, no generalization claim.
      phi=np.c_[np.ones(400),X];A=phi[train].T@phi[train]+np.diag(np.r_[0,np.full(25,alpha)]);u=np.linalg.solve(A,phi[p].T);gain=(phi[test]@u)/(1+np.sum(phi[p].T*u,axis=0));res=Z[0,p]-pred[p];delta=gain[:,:,None]*res[None,:,:];score=-np.mean((pred[test,None,:]+delta-Z[0,test,None,:])**2,axis=(0,2))
     else:
      transfer=[];gated=[]
      for i in p:
       same=[j for j in train if di[j]==di[i]];dd=np.sum((context[li[i]]-context[li[same]])**2,axis=1);ww=np.exp(-dd/2);ww/=ww.sum();transfer.append(ww@Z[0,same]);initial=[j for j in pilot if di[j]==di[i]];j=initial[np.argmin(np.sum((context[li[i]]-context[li[initial]])**2,axis=1))];gated.append((Y[0,j]*np.clip((C[li[i]]+.1)/(C[li[j]]+.1),.5,2))@V.T)
      score=np.stack([pred[p],transfer,gated]).var(0).sum(1)
     chosen=int(rs.choice(p[np.isclose(score,score.max(),rtol=0,atol=1e-12)]))
    assert chosen in rest and chosen not in test;rest.remove(chosen);train.append(chosen);picked.append(chosen)
   orders.append(dict(seed=seedindex,design=design,method=method,draw=draw,order=picked))
  print(seedindex,design,method,'complete',flush=True)
 pd.DataFrame(rows).to_csv(OUT/f'metrics_seed{seedindex}.csv',index=False);(OUT/f'orders_seed{seedindex}.json').write_text(json.dumps(orders))
print('DONE',seedindex,flush=True)
