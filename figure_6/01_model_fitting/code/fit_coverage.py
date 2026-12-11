from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/virtual_cell_fresh_start_20261112');H=B/'comparison_coverage8000_20261117';H.mkdir(exist_ok=True);F=B/'frozen_model'
p=json.loads((B/'comparison_unregularized_20261117/UNREGULARIZED_PARAMETERS.json').read_text())
r=pd.read_csv(F/'fitting_data/17_coverage_relationships_20261116/trajectory_coverage_amplitude.csv')
curves=pd.read_csv(F/'fitting_data/05_results/expanded384/measured_curves.csv');end=curves[curves.added_cells.eq(8000)][['trajectory_id','gain_from_baseline']];assert len(end)==384 and end.trajectory_id.nunique()==384
r=r.merge(end,on='trajectory_id',validate='one_to_one');n=np.arange(80)*100.;k=np.log1p(100/((n+p['s'])*(n+p['s']+101)));ks=k.sum();r['target_amplitude']=r.gain_from_baseline/ks;r['w']=1/r.groupby(['burn_id','group']).trajectory_id.transform('size');r['line_status']=np.where(r.group.str.startswith('new_line'),'new','old')
def fit_slope(q,feature,fixed_cell=0,strata=['burn_id']):
 def obj(t):
  total=0
  for _,z in q.groupby(strata):
   f=np.exp(-t*z[feature].to_numpy()/1000-fixed_cell*z.Ncell.to_numpy()/1000);w=z.w.to_numpy();y=z.target_amplitude.to_numpy();a=max(0,np.sum(w*f*y)/np.sum(w*f*f));total+=np.sum(w*(a*f-y)**2)
  return float(total)
 grid=np.r_[0,np.geomspace(1e-6,10,241)];v=np.array([obj(t) for t in grid]);j=v.argmin();t=grid[j]
 if 0<j<len(grid)-1:
  opt=minimize_scalar(obj,bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':1e-12})
  if opt.fun<v[j]:t=float(opt.x)
 return float(t)
tc=fit_slope(r[r.group.isin(['new_line_new_drug','old_line_new_drug'])],'Ncell')
td=fit_slope(r[r.group.ne('random')],'Ndrug',tc,['burn_id','line_status'])
f=np.exp(-tc*r.Ncell.to_numpy()/1000-td*r.Ndrug.to_numpy()/1000);w=r.w.to_numpy();y=r.target_amplitude.to_numpy();A=max(0,np.sum(w*f*y)/np.sum(w*f*f))
new=dict(p,A=float(A),theta_cell_per_1000=tc,theta_drug_per_1000=td,status='CUMULATIVE_8000_COVERAGE_COMPARISON');(H/'PARAMETERS.json').write_text(json.dumps(new,indent=2))
sim=pd.read_csv(B/'comparison_unregularized_20261117/unregularized_first_round_predictions.csv')[['trajectory_id','similarity_cell','similarity_drug']];r=r.merge(sim,on='trajectory_id',validate='one_to_one');cor=np.exp(p['intercept']+p['beta_cell']*r.similarity_cell+p['beta_drug']*r.similarity_drug)
r['previous_coverage']=p['A']*np.exp(-p['theta_cell_per_1000']*r.Ncell/1000-p['theta_drug_per_1000']*r.Ndrug/1000)*ks;r['new_coverage']=A*f*ks;r['new_full_fixed_beta']=r.new_coverage*cor;r.to_csv(H/'endpoint_predictions.csv',index=False)
metrics=[]
for col in ['previous_coverage','new_coverage','new_full_fixed_beta']:
 ww=w/w.sum();obs=r.gain_from_baseline.to_numpy();err=r[col].to_numpy()-obs;metrics.append(dict(model=col,rmse=float(np.sqrt(np.sum(ww*err**2))),r2=float(1-np.sum(ww*err**2)/np.sum(ww*(obs-np.sum(ww*obs))**2))))
pd.DataFrame(metrics).to_csv(H/'metrics.csv',index=False)
groups=['new_line_new_drug','new_line_old_drug','old_line_new_drug','old_line_old_drug','random'];colors=['#8C3F8D','#D58A18','#2878B5','#555555','#16816D'];labels=['New line / new drug','New line / old drug','Old line / new drug','Old line / old drug','Random']
plt.rcParams.update({'font.size':12,'pdf.fonttype':42});fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout='constrained');lo=min(r.gain_from_baseline.min(),r.previous_coverage.min(),r.new_coverage.min());hi=max(r.gain_from_baseline.max(),r.previous_coverage.max(),r.new_coverage.max());lim=(lo-.05*(hi-lo),hi+.05*(hi-lo))
for ax,col,title in zip(axes,['previous_coverage','new_coverage'],['Coverage fitted to first 10 increments','Coverage fitted to gain at 8,000 cells']):
 for g,c,l in zip(groups,colors,labels):
  z=r[r.group.eq(g)];ax.scatter(z.gain_from_baseline,z[col],s=24,alpha=.6,color=c,edgecolors='none',label=l)
 ax.plot(lim,lim,'--',color='.5',lw=1);ax.set(xlim=lim,ylim=lim,xlabel='Observed gain at 8,000 cells',ylabel='Coverage-predicted gain at 8,000 cells',title=title);ax.spines[['top','right']].set_visible(False)
axes[0].legend(frameon=False,fontsize=8,loc='upper left')
for ext in ['png','pdf']:fig.savefig(H/f'coverage8000_comparison.{ext}',dpi=180)
manifest=dict(target='Observed I(8000)-I(0), one endpoint per trajectory; not sum of errors along cumulative curve',trajectories=384,kernel_sum=float(ks),s_fixed=p['s'],fit='Cell slope from new/new vs old/new with burn-in nuisance amplitudes; shared drug slope from both line-status contrasts with burn-in x line-status nuisance amplitudes; global A on all groups including random',weights='Equal burn-in/group total weight',counts='Fixed pilot coverage, as in original calibration; no sequential rollout performed',beta='Retained unregularized coefficients unchanged; excluded from coverage calibration',parameters=new,metrics=metrics)
(H/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2));print(r.groupby('group')[['gain_from_baseline','previous_coverage','new_coverage','new_full_fixed_beta']].mean().to_string())
