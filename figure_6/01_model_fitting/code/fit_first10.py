"""First10 versus84 finite-step calibration, same336 trajectories and mixture axis."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent;B=H.parent;F=B/'06_final_model_20261115'
d=pd.read_csv(F/'predictions.csv');d=d[d.group.ne('old_line_old_drug')].sort_values(['trajectory_id','step']);ids=sorted(d.trajectory_id.unique());Y=np.stack([d[d.trajectory_id.eq(t)].observed_delta.to_numpy() for t in ids]);meta=d[d.step.eq(1)].set_index('trajectory_id').loc[ids];groups=meta.group.to_numpy();burns=meta.burn_id.to_numpy();bids=sorted(set(burns));ixall=np.arange(336);N=np.arange(84)*100.;assert Y.shape==(336,84)
lg=np.linspace(np.log(.01),np.log(1e8),1001);grid=np.exp(lg);gnames=['new_line_new_drug','new_line_old_drug','old_line_new_drug','random'];display=['new_line_new_drug','new_line_old_drug','random'];labels=['New line / new drug','New line / familiar drug','Random'];colors=['#8C3F8D','#D58A18','#16816D']
def kernel(s):return np.log1p(100/((N+s)*(N+s+101)))
cache={}
def fit(ix,nrounds):
 y=Y[ix,:nrounds];yy=(y*y).sum(1)
 def obj(ls):
  k=kernel(np.exp(ls))[:nrounds];k/=np.linalg.norm(k);return yy-np.maximum(y@k,0)**2
 if nrounds not in cache:
  ks=np.stack([kernel(s)[:nrounds] for s in grid]);ks/=np.linalg.norm(ks,axis=1)[:,None];cache[nrounds]=(Y[:,:nrounds]**2).sum(1)[:,None]-np.maximum(Y[:,:nrounds]@ks.T,0)**2
 v=cache[nrounds][ix].sum(0);j=int(v.argmin())
 if j in [0,len(grid)-1]:ls=lg[j];bound='lower' if j==0 else 'upper'
 else:ls=minimize_scalar(lambda a:float(obj(a).sum()),bounds=(lg[j-1],lg[j+1]),method='bounded').x;bound='none'
 s=float(np.exp(ls));k=kernel(s)[:nrounds];C=np.maximum(y@k/(k@k),0)
 return dict(s=s,SSE=float(((y-C[:,None]*k)**2).sum()),bound=bound,trajectories=len(ix),fit_rounds=nrounds),C

def predict(s,ix,cal):
 k=kernel(s);cc=np.maximum(Y[ix,:cal]@k[:cal]/(k[:cal]@k[:cal]),0);return cc[:,None]*k
shared=[];grows=[];brows=[];loo=[];bootrows=[];prof=[];preds={};rng=np.random.default_rng(20261115);w=rng.multinomial(12,np.ones(12)/12,2000)
for nr in [84,10]:
 rr,C=fit(ixall,nr);shared.append(rr);preds[nr]=C[:,None]*kernel(rr['s']);R=cache[nr];rb=np.stack([R[burns==bid].sum(0) for bid in bids]);boot=grid[(w@rb).argmin(1)];bootrows.extend(dict(fit_rounds=nr,replicate=i,s=float(s)) for i,s in enumerate(boot));prof.extend(dict(fit_rounds=nr,s=float(s),SSE=float(v)) for s,v in zip(grid,R.sum(0)))
 for bid in bids:
  r,_=fit(ixall[burns==bid],nr);brows.append(dict(burn_id=bid,group='all336',**r))
  r,_=fit(ixall[burns!=bid],nr);loo.append(dict(omitted_burnin=bid,**r))
 for g in gnames:
  ix=ixall[groups==g];r,_=fit(ix,nr);grows.append(dict(group=g,**r))
  for bid in bids:
   r,_=fit(ix[burns[ix]==bid],nr);brows.append(dict(group=g,burn_id=bid,**r))
 print('SHARED '+json.dumps(rr),flush=True)
sh=pd.DataFrame(shared);gg=pd.DataFrame(grows);bb=pd.DataFrame(brows);ll=pd.DataFrame(loo);boot=pd.DataFrame(bootrows)
sh.to_csv(H/'shared_estimates.csv',index=False);gg.to_csv(H/'group_estimates.csv',index=False);bb.to_csv(H/'burnin_estimates.csv',index=False);ll.to_csv(H/'leave_one_burnin_out.csv',index=False);boot.to_csv(H/'block_resampling.csv',index=False);pd.DataFrame(prof).to_csv(H/'profiles.csv',index=False)
old=json.loads((B/'09_finite_s_variability_20261115/VERIFIED.json').read_text());np.testing.assert_allclose(sh[sh.fit_rounds.eq(84)].s.iloc[0],old['shared']['s'],rtol=2e-5)
# In-sample error and fair early-amplitude comparison: hold s84 fixed but refit C on10.
s84=float(sh[sh.fit_rounds.eq(84)].s.iloc[0]);p84c10=predict(s84,ixall,10);metrics=[]
for name,p in [('s84_C84',preds[84]),('s84_C10',p84c10),('s10_C10',preds[10])]:
 for label,start,stop in [('rounds1_10',0,10),('rounds11_20',10,20),('rounds21_84',20,84)]:
  sq=(p[:,start:stop]-Y[:,start:stop])**2;metrics.append(dict(model=name,segment=label,RMSE=float(np.sqrt(sq.mean())),SSE=float(sq.sum()),points=int(sq.size)))
pd.DataFrame(metrics).to_csv(H/'window_errors.csv',index=False)
# Held-out burn-in s, with matched calibration observations for its nuisance C.
cv=[]
for bid in bids:
 test=ixall[burns==bid]
 for nr in [84,10]:
  s=float(ll[ll.omitted_burnin.eq(bid)&ll.fit_rounds.eq(nr)].s.iloc[0])
  for cal,segments in [(3,[('rounds4_10',3,10)]),(10,[('rounds11_20',10,20)])]:
   p=predict(s,test,cal)
   for label,start,stop in segments:
    for g in gnames:
     mask=groups[test]==g;sq=(p[mask,start:stop]-Y[test[mask],start:stop])**2;cv.append(dict(omitted_burnin=bid,fit_rounds=nr,calibration_rounds=cal,group=g,segment=label,SSE=float(sq.sum()),points=int(sq.size)))
cv=pd.DataFrame(cv);cv.to_csv(H/'heldout_burnin_errors.csv',index=False);cvsummary=cv.groupby(['fit_rounds','calibration_rounds','segment'])[['SSE','points']].sum();cvsummary['RMSE']=np.sqrt(cvsummary.SSE/cvsummary.points);cvsummary.to_csv(H/'heldout_burnin_summary.csv')
cvgroup=cv.groupby(['fit_rounds','group','segment'])[['SSE','points']].sum();cvgroup['RMSE']=np.sqrt(cvgroup.SSE/cvgroup.points);cvgroup.to_csv(H/'heldout_group_summary.csv')
st=[]
for nr in [84,10]:
 for group in ['all336']+gnames:
  q=bb[bb.fit_rounds.eq(nr)&bb.group.eq(group)];v=q.s.to_numpy();interior=q.bound.eq('none').all();st.append(dict(fit_rounds=nr,group=group,min_s=float(v.min()),median_s=float(np.median(v)),max_s=float(v.max()),fold_range=float(v.max()/v.min()) if interior else None,log_s_SD=float(np.std(np.log(v),ddof=1)) if interior else None,boundary_fits=int(q.bound.ne('none').sum())))
pd.DataFrame(st).to_csv(H/'stability_summary.csv',index=False)
examples=[]
for tid in ['B01_T13','B06_T13']:
 i=ids.index(tid)
 for k in range(84):examples.append(dict(trajectory_id=tid,step=k+1,N_before=int(N[k]),observed=Y[i,k],fit84=preds[84][i,k],fit10=preds[10][i,k],fit84_C10=p84c10[i,k]))
ex=pd.DataFrame(examples);ex.to_csv(H/'example_predictions.csv',index=False)
plt.rcParams.update({'font.size':15,'axes.labelsize':17,'xtick.labelsize':13,'ytick.labelsize':15,'legend.fontsize':12,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
for ax,tid in zip(axes,['B01_T13','B06_T13']):
 q=ex[ex.trajectory_id.eq(tid)&ex.step.le(20)];ax.plot(q.N_before,q.observed,color='#555555',lw=.8,label='Measured')
 ax.plot(q.N_before,q.fit84,color='#2878B5',lw=2,label='84-round fit');ax.plot(q.N_before,q.fit10,color='#D58A18',lw=2,label='10-round fit');ax.axvline(950,color='#999999',ls='--',lw=.8);ax.set_title(tid);ax.set_xlabel('Previously acquired mixture cells');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.12)
axes[0].set_ylabel(r'$\Delta I$ per 100-cell batch');axes[0].ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True);axes[1].legend(frameon=False);fig.tight_layout()
for ext in ['png','pdf','svg']:fig.savefig(H/f'first10_example_fits.{ext}',dpi=200)
plt.close(fig)
fig,ax=plt.subplots(figsize=(11,5.5))
for j,(group,col) in enumerate(zip(display,colors)):
 for nr,marker,offset in [(84,'o',-.13),(10,'s',.13)]:
  q=bb[bb.fit_rounds.eq(nr)&bb.group.eq(group)];ys=np.full(12,j+offset)+np.linspace(-.06,.06,12)
  for bound,mark in [('none',marker),('lower','<'),('upper','>')]:
   m=q.bound.eq(bound);ax.scatter(q.loc[m,'s'],ys[m],s=40,color=col,marker=mark,alpha=.65)
  r=gg[gg.fit_rounds.eq(nr)&gg.group.eq(group)].iloc[0];ax.scatter(r.s,j+offset,s=115,color=col,marker=marker,edgecolors='black',linewidths=1,zorder=4)
ax.set_xscale('log');ax.set_yticks(range(3),labels);ax.set_ylim(2.5,-.5);ax.set_xlabel('$s$ (mixture cells)');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.12)
fig.legend([Line2D([0],[0],marker='o',ls='',color='#666666'),Line2D([0],[0],marker='s',ls='',color='#666666')],['84-round ΔI fit','10-round ΔI fit'],loc='lower center',bbox_to_anchor=(.60,.015),ncol=2,frameon=False);fig.tight_layout(rect=[0,.12,1,1])
for ext in ['png','pdf','svg']:fig.savefig(H/f'first10_s_variability.{ext}',dpi=200)
plt.close(fig)
report=dict(shared=shared,stability=st,window_errors=metrics,heldout_errors=cvsummary.reset_index().to_dict('records'),block_ranges={str(nr):list(map(float,np.quantile(boot[boot.fit_rounds.eq(nr)].s,[.025,.975]))) for nr in [84,10]},leave_one_burnin_ranges={str(nr):[float(ll[ll.fit_rounds.eq(nr)].s.min()),float(ll[ll.fit_rounds.eq(nr)].s.max())] for nr in [84,10]},formula='DeltaI_tk=C_t*log1p(100/((N_k+s)*(N_k+s+101)))',first10='Rounds1-10, pre-addition N=0..900;1000 total added mixture cells at final endpoint',caveats=['Same336 trajectories and finite-log stepwise model; familiar-line groups removed from display only.','Better first10 in-sample error alone is expected when fitting only those points.','Held-out burn-in s is fitted on other burn-ins; C is calibrated on its first3 rounds for rounds4-10, or first10 for rounds11-20. Target outcomes never enter its amplitude calibration.','Burn-ins and evaluation conditions overlap; held-out prediction is not independent biological validation.','Whole-burn-in resampling gives sensitivity ranges, not iid confidence intervals.','Full84 parameters use later observations in other burn-ins; the same held-out target outcomes are excluded for both.'])
(H/'SUMMARY.json').write_text(json.dumps(report,indent=2));print('COMPLETE '+json.dumps(report),flush=True)
