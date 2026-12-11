from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/virtual_cell_fresh_start_20261112');S=B/'comparison_coverage8000_20261117';H=B/'comparison_beta8000_20261117';H.mkdir(exist_ok=True)
p=json.loads((S/'PARAMETERS.json').read_text());d=pd.read_csv(S/'endpoint_predictions.csv');assert len(d)==384 and d.trajectory_id.nunique()==384;d['included_in_beta_fit']=d.group.ne('old_line_old_drug');q=d[d.included_in_beta_fit].copy();assert len(q)==336
x=q[['similarity_cell','similarity_drug']].to_numpy();y=(q.gain_from_baseline/q.new_coverage).to_numpy();w=1/q.groupby(['burn_id','group']).trajectory_id.transform('size').to_numpy();w/=w.sum();mu=np.sum(w[:,None]*x,axis=0);X=np.c_[np.ones(len(q)),x-mu]
def fun(b):return np.sqrt(w)*(np.exp(X@b)-y)
def jac(b):return (np.sqrt(w)*np.exp(X@b))[:,None]*X
fits=[least_squares(fun,v,jac=jac,max_nfev=10000,ftol=1e-13,xtol=1e-13,gtol=1e-12) for v in [[np.log(np.sum(w*y)),0,0],[0,1,-1],[0,-1,1],[0,3,-3]]];fit=min(fits,key=lambda z:sum(z.fun**2));assert fit.success and np.isfinite(fit.x).all();b=fit.x.copy();b[0]-=mu@b[1:]
assert all(np.isclose(sum(z.fun**2),sum(fit.fun**2),rtol=1e-7,atol=1e-10) for z in fits)
new=dict(p,intercept=float(b[0]),beta_cell=float(b[1]),beta_drug=float(b[2]),ridge_lambda=0.,status='CUMULATIVE_8000_BETA_COMPARISON_NOT_FROZEN');(H/'PARAMETERS.json').write_text(json.dumps(new,indent=2))
d['observed_ratio']=d.gain_from_baseline/d.new_coverage;d['correction_factor']=np.exp(b[0]+b[1]*d.similarity_cell+b[2]*d.similarity_drug);d['full_prediction']=d.new_coverage*d.correction_factor;d.to_csv(H/'predictions.csv',index=False)
rows=[]
for scope in ['fit_groups','all_groups']+list(d.group.unique()):
 z=d[d.included_in_beta_fit] if scope=='fit_groups' else d if scope=='all_groups' else d[d.group.eq(scope)]
 ww=1/z.groupby(['burn_id','group']).trajectory_id.transform('size').to_numpy();ww/=ww.sum();obs=z.gain_from_baseline.to_numpy()
 for model,col in [('coverage_only','new_coverage'),('previous_beta','new_full_fixed_beta'),('refitted_beta','full_prediction')]:
  pred=z[col].to_numpy();err=pred-obs;rows.append(dict(scope=scope,model=model,n=len(z),rmse=float(np.sqrt(np.sum(ww*err**2))),r2=float(1-np.sum(ww*err**2)/np.sum(ww*(obs-np.sum(ww*obs))**2)),observed_mean=float(np.sum(ww*obs)),predicted_mean=float(np.sum(ww*pred))))
pd.DataFrame(rows).to_csv(H/'metrics.csv',index=False)
groups=['new_line_new_drug','new_line_old_drug','old_line_new_drug','old_line_old_drug','random'];colors=['#8C3F8D','#D58A18','#2878B5','#555555','#16816D'];labels=['New line / new drug','New line / old drug','Old line / new drug','Old line / old drug (excluded from β fit)','Random']
plt.rcParams.update({'font.size':13,'pdf.fonttype':42});fig,ax=plt.subplots(figsize=(7.7,6.5),layout='constrained')
for g,c,l in zip(groups,colors,labels):
 z=d[d.group.eq(g)];ax.scatter(z.gain_from_baseline,z.full_prediction,s=28,alpha=.6,color=c,edgecolors='none',marker='x' if g=='old_line_old_drug' else 'o',label=l)
lo=min(d.gain_from_baseline.min(),d.full_prediction.min());hi=max(d.gain_from_baseline.max(),d.full_prediction.max());pad=.05*(hi-lo);lim=(lo-pad,hi+pad);ax.plot(lim,lim,'--',color='.5',lw=1);ax.set(xlim=lim,ylim=lim,xlabel='Observed gain at 8,000 cells',ylabel='Full-model predicted gain at 8,000 cells');ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=9,loc='upper left');ax.set_aspect('equal',adjustable='box')
for ext in ['png','pdf','svg']:fig.savefig(H/f'full_model_observed_predicted.{ext}',dpi=190)
manifest=dict(parameters=new,fit_n=336,excluded='old_line_old_drug (48 trajectories); excluded from beta fit only, not prior coverage fit',objective='Equal burn-in/group weighted mean squared error of observed I8000-I0 / fixed coverage prediction against exp(a + beta_cell*S_cell + beta_drug*S_drug)',regularization='None; no sign constraints; free intercept; raw cosine features; numerical centering inverted',fixed='s,A,theta_cell,theta_drug,PRnet minimum-pilot similarity features',counts='Fixed pilot counts as used for cumulative coverage calibration; not a sequential updated-count validation',diagnostics='Retrospective reused-data fit; excluded group is not an independent holdout',fit_success=bool(fit.success),multistart_agreement=True,correction_range=[float(d.correction_factor.min()),float(d.correction_factor.max())])
(H/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2));print(pd.DataFrame(rows).to_string(index=False))
