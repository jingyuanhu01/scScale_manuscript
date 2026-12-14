from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
D=Path(__file__).resolve().parent;R=D/'results';B=D.parent
sys.path.insert(0,str(B));from common import sha,write_json
P=json.loads((D/'protocol.json').read_text())
def fit(n,y,w):
 def calc(la):
  A=np.exp(la);x=np.log1p(A/n);xc=x-w@x;yc=y-w@y
  C=max(0.,-float(w@(xc*yc)/(w@(xc*xc))))
  b=w@y+C*(w@x);err=y-b+C*x
  return float(w@(err*err)),b,C,A
 grid=np.linspace(-12,18,241);err=np.array([calc(v)[0] for v in grid]);j=int(err.argmin())
 z=minimize_scalar(lambda t:calc(t)[0],bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method='bounded')
 _,b,C,A=calc(z.x);return b,C,A,j in (0,len(grid)-1)
def bootstrap(n,Y,w,idx):
 y=Y[idx].mean(1);g=np.linspace(-12,18,601);x=np.log1p(np.exp(g[:,None])/n[None,:]);xc=x-(x@w)[:,None];v=(xc*xc)@w
 ym=y@w;yc=y-ym[:,None];cov=-(yc*w)@xc.T
 C=np.maximum(0,cov/v);err=(yc*yc)@w
 e=err[:,None]-C*C*v[None,:]
 j=e.argmin(1);i=np.arange(len(j));a=g[j].copy();okay=(j>0)&(j<len(g)-1)
 t=i[okay];k=j[okay];den=e[t,k-1]-2*e[t,k]+e[t,k+1]
 p=np.divide(.5*(e[t,k-1]-e[t,k+1]),den,out=np.zeros_like(den),where=den>1e-20)
 a[okay]+=np.clip(p,-.5,.5)*(g[1]-g[0])
 A=np.exp(a);x=np.log1p(A[:,None]/n);xm=x@w;xc=x-xm[:,None]
 C=np.maximum(0,-(yc*xc)@w/((xc*xc)@w));b=ym+C*xm
 return b,C*A,~okay
ci=int(sys.argv[1]);v=P['selected'][ci];name=v['dataset'];rank=v['rank'];depths=P['retentions'];ns=np.array(v['n_grid'],float);rows=[]
for rep in range(P['replicates']):
 x=D/'runs'/name/f'rep{rep:02d}';c=json.loads((x/'COMPLETE.json').read_text());f=x/'scores.csv'
 assert c['scores_sha256']==sha(f) and c['protocol_sha256']==sha(D/'protocol.json') and c['source_sha256']==sha(D/'run_rep.py') and c['engine_sha256']==sha(D/'engine.py') and c['calibration_sha256']==sha(D/'calibration'/f'{name}.npz')
 z=pd.read_csv(f);assert len(z)==c['rows']==len(ns)*len(depths)*len(P['methods'])
 assert not z.duplicated(['method','n','retention']).any() and set(z.n)==set(ns) and set(z.retention)==set(depths)
 rows.append(z)
d=pd.concat(rows,ignore_index=True);rng=np.random.default_rng(np.random.SeedSequence([P['seed'],ci,900]));idx=rng.integers(P['replicates'],size=(4000,P['replicates']))
fits=[];curves=[];adj=[];tails=[];summ=[];delta_rows=[]
for method in P['methods']:
 data=d[d.method==method];bk={};fK={};fI={};ov_list=[]
 base=data[data.retention==1.].pivot(index='replicate',columns='n',values='I').reindex(columns=ns).to_numpy()
 for f in depths:
  z=data[data.retention==f];Y=z.pivot(index='replicate',columns='n',values='I').reindex(columns=ns).to_numpy()
  y=Y.mean(0);sd=Y.std(0,ddof=1);w=1/np.maximum(sd,.01)**2;w/=w.sum()
  bb,cc,A,bd=fit(ns,y,w);pred=bb-cc*np.log1p(A/ns);K=cc*A
  bis,ks,bound=bootstrap(ns,Y,w,idx);bk[f]=ks;fK[f]=K;fI[f]=bb
  lo,hi=np.quantile(ks,[.025,.975]);ilo,ihi=np.quantile(bis,[.025,.975])
  last=z[z.n==ns[-1]];U=last.median_UMI.mean();ol=last.loading_overlap.mean();ov_list.append(ol)
  fits.append(dict(dataset=name,method=method,rank=rank,retention=f,median_UMI=U,I_inf=bb,I_inf_lo=ilo,I_inf_hi=ihi,C=cc,A=A,K=K,K_lo=lo,K_hi=hi,boundary=bd,bootstrap_boundary_fraction=bound.mean(),R2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),RMSE=np.sqrt(np.mean((y-pred)**2)),mean_loading_overlap=ol,n_repeats=len(Y)))
  for j,N in enumerate(ns):
   curves.append(dict(dataset=name,method=method,rank=rank,retention=f,n=int(N),median_UMI=U,I_obs=y[j],I_fit=pred[j],I_sd=sd[j]))
  for mn in [1000,4000,8000]:
   mask=ns>=mn
   if mask.sum()<4:continue
   x=1/ns[mask];x-=x.mean();x=-x/(x@x)
   Krep=Y[:,mask]@x;Kbase=base[:,mask]@x
   vlo,vhi=np.quantile(Krep[idx].mean(1),[.025,.975]);dl,dh=np.quantile((Krep-Kbase)[idx].mean(1),[.025,.975])
   tails.append(dict(dataset=name,method=method,rank=rank,retention=f,median_UMI=U,n_min=mn,K_obs=Krep.mean(),ci_low=vlo,ci_high=vhi,delta_obs=(Krep-Kbase).mean(),delta_low=dl,delta_high=dh,n_sizes=int(mask.sum())))
 for fl,fh in zip(depths[:-1],depths[1:]):
  delta=bk[fl]-bk[fh];lo,hi=np.quantile(delta,[.025,.975])
  adj.append(dict(dataset=name,method=method,rank=rank,retention_low=fl,retention_high=fh,delta_K=fK[fl]-fK[fh],delta_low=lo,delta_high=hi,prob_positive=(delta>0).mean()))
 for f in depths:
  delta=bk[f]-bk[depths[-1]];lo,hi=np.quantile(delta,[.025,.975]);delta_rows.append(dict(dataset=name,method=method,rank=rank,retention=f,delta_K=fK[f]-fK[depths[-1]],delta_low=lo,delta_high=hi,prob_positive=(delta>0).mean()))
 contrast=bk[depths[0]]-bk[depths[-1]];ll,hh=np.quantile(contrast,[.025,.975])
 ff=pd.DataFrame(fits);ss=ff[ff.method==method].sort_values('retention')
 stable=len(depths)-1
 while stable>0 and ov_list[stable-1]>=.95:stable-=1
 fstable=depths[stable];stable_contrast=bk[fstable]-bk[1.];slo,shi=np.quantile(stable_contrast,[.025,.975])
 summ.append(dict(dataset=name,method=method,rank=rank,depths=depths,replicates=P['replicates'],mean_R2=float(ss.R2.mean()),ceiling_monotone=bool(np.all(np.diff(ss.I_inf)>0)),K_point_estimates_monotone=bool(np.all(np.diff(ss.K)<0)),endpoint_delta_K=float(fK[depths[0]]-fK[depths[-1]]),endpoint_delta_CI=[float(ll),float(hh)],minimum_measured_overlap=float(ss.mean_loading_overlap.min()),adjacent_positive=int(sum(a['delta_K']>0 for a in adj if a['method']==method)),adjacent_CI_positive=int(sum(a['delta_low']>0 for a in adj if a['method']==method)),n_adjacent=len(depths)-1,diagnostic_stable_min_retention=fstable,stable_delta_K=float(fK[fstable]-fK[1.]),stable_delta_CI=[float(slo),float(shi)],native_K=float(fK[1.]),minimum_retention_K=float(fK[depths[0]]),native_ceiling=float(fI[1.]),minimum_retention_ceiling=float(fI[depths[0]])))
 print(name,method,'R2',round(summ[-1]['mean_R2'],3),'K',round(fK[1.],3),'->',round(fK[depths[0]],3),'CI',round(ll,3),round(hh,3),'stable range',fstable,'stable increase',round(fK[fstable]-fK[1.],2),'stable CI',round(slo,2),round(shi,2),flush=True)
d.to_csv(R/f'{name}_all_scores.csv',index=False)
for a,z in [('per_depth_fits',fits),('learning_curves',curves),('adjacent_K_contrasts',adj),('tail_sensitivity',tails),('native_K_contrasts',delta_rows)]:pd.DataFrame(z).to_csv(R/f'{name}_{a}.csv',index=False)
write_json(R/f'{name}_SUMMARY.json',dict(status='PASS',summary=summ))
