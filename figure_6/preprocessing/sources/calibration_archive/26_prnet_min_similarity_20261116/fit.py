from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent;B=H.parent
r=pd.read_csv(H/'prnet_similarity_inputs.csv');C=r.coverage_amplitude.to_numpy();S=r[['similarity_cell','similarity_drug']].to_numpy();X=S.copy();s=239.38;N=np.arange(10)*100.;K=np.log1p(100/((N+s)*(N+s+101)));ksum=K.sum()
z=np.load(B/'06_final_model_20261115/design_features.npz');lookup={t:i for i,t in enumerate(z['trajectory_id'].astype(str))};Y=z['delta_I'][[lookup[t] for t in r.trajectory_id],:10];G=Y.sum(1);base=C*ksum
# Independently verify endpoint gain against measured round 10 minus baseline.
d=pd.read_csv(B/'05_results/expanded384/measured_curves.csv');ep=d[d.step.isin([0,10])].pivot(index='trajectory_id',columns='step',values='information');np.testing.assert_allclose(G,(ep[10]-ep[0]).loc[r.trajectory_id],atol=1e-12)
groups=['new_line_new_drug','new_line_old_drug','old_line_new_drug','old_line_old_drug','random'];burns=sorted(r.burn_id.unique());blocks=[np.flatnonzero((r.burn_id.eq(b)&r.group.eq(g)).to_numpy()) for b in burns for g in groups];w=np.zeros(len(r))
for ix in blocks:X[ix]-=X[ix].mean(0);w[ix]=1/len(ix)
def pred(beta):
 eta=X@beta;p=np.empty(len(r));J=np.empty((len(r),2))
 for ix in blocks:
  a=base[ix]*np.exp(eta[ix]-eta[ix].max());a/=a.sum();p[ix]=base[ix].sum()*a;J[ix]=p[ix,None]*(X[ix]-a@X[ix])
 return p,J
def fit(mask):
 ww=w[mask]/w[mask].sum();scale=np.maximum(np.sqrt(np.sum(ww[:,None]*X[mask]**2,axis=0)),1e-8)
 # A common scale improves numerical conditioning without changing the minimizer.
 unit=ksum
 def obj(b):
  p,J=pred(b/scale);res=(p[mask]-G[mask])/unit;return float(np.sum(ww*res**2)),2*(J[mask]/scale/unit).T@(ww*res)
 sols=[minimize(obj,start,jac=True,method='BFGS',options={'gtol':1e-9,'maxiter':1500}) for start in [np.zeros(2),np.array([.1,.1]),np.array([-.1,-.1])]];best=min(sols,key=lambda q:q.fun);assert np.linalg.norm(best.jac)<1e-6
 return best.x/scale,scale,[float(q.fun) for q in sols]
beta,scale,starts=fit(np.ones(len(r),bool));P,J=pred(beta);cv=np.empty(len(r));folds=[]
for b in burns:
 mask=r.burn_id.ne(b).to_numpy();bb,_,_=fit(mask);pp,_=pred(bb);cv[~mask]=pp[~mask];folds.append(dict(heldout_burnin=b,beta_cell=bb[0],beta_drug=bb[1]))
for ix in blocks:np.testing.assert_allclose(P[ix].sum(),base[ix].sum(),rtol=1e-12);np.testing.assert_allclose(cv[ix].sum(),base[ix].sum(),rtol=1e-12)
for j in range(2):
 step=np.zeros(2);step[j]=1e-5;np.testing.assert_allclose((pred(beta+step)[0]-pred(beta-step)[0])/2e-5,J[:,j],atol=1e-10,rtol=1e-5)
def center(a):
 out=a.copy()
 for ix in blocks:out[ix]-=a[ix].mean()
 return out
metrics=[]
for group in ['all']+groups:
 mask=np.ones(len(r),bool) if group=='all' else r.group.eq(group).to_numpy();ww=w[mask]/w[mask].sum()
 for name,p in [('coverage',base),('beta_full_fit',P),('beta_heldout',cv)]:metrics.append(dict(group=group,model=name,endpoint_RMSE=float(np.sqrt(np.sum(ww*(G[mask]-p[mask])**2))),within_group_endpoint_RMSE=float(np.sqrt(np.sum(ww*(center(G)[mask]-center(p)[mask])**2)))))
m=pd.DataFrame(metrics);m.to_csv(H/'endpoint_metrics.csv',index=False);pd.DataFrame(folds).to_csv(H/'leave_burnin_out_betas.csv',index=False)
r['observed_round10_gain']=G;r['coverage_predicted_round10_gain']=base;r['round10_endpoint_ratio']=G/base;r['endpoint_beta_factor']=P/base;r['endpoint_beta_prediction']=P;r['heldout_endpoint_prediction']=cv;r.to_csv(H/'trajectory_predictions.csv',index=False)
labels=['New line / new drug','New line / old drug','Old line / new drug','Old line / old drug','Random'];colors=['#8C3F8D','#D58A18','#2878B5','#555555','#16816D'];plt.rcParams.update({'font.size':14,'axes.labelsize':16,'xtick.labelsize':12,'ytick.labelsize':12,'pdf.fonttype':42})
fig,axes=plt.subplots(5,2,figsize=(11,14),sharey=True)
for i,(group,label,color) in enumerate(zip(groups,labels,colors)):
 q=r[r.group.eq(group)]
 for j,(feature,title) in enumerate([('similarity_cell','PRnet minimum-line similarity'),('similarity_drug','PRnet minimum-drug similarity')]):
  ax=axes[i,j];ax.scatter(q[feature],q.round10_endpoint_ratio,s=27,alpha=.6,color=color,edgecolors='none');ax.axhline(1,color='#888888',lw=.8,ls='--');ax.axhline(0,color='#AAAAAA',lw=.5)
  order=np.argsort(q[feature].to_numpy());chunks=np.array_split(order,min(8,len(q)//4));xx=[];yy=[];sx=q[feature].to_numpy();fy=q.endpoint_beta_factor.to_numpy()
  for chunk in chunks:xx.append(sx[chunk].mean());yy.append(fy[chunk].mean())
  ax.plot(xx,yy,color=color,lw=2,marker='D',markersize=3,zorder=4);
  if np.ptp(sx)<1e-10:ax.set_xlim(.98,1.02);ax.set_xticks([.98,1.,1.02])
  ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.12);ax.set_xlabel(title);ax.ticklabel_format(axis='x',style='plain',useOffset=False)
  if j==0:ax.set_ylabel(label,fontsize=14)
fig.supylabel('Round-10 gain / coverage-predicted gain',fontsize=18,x=.015);fig.subplots_adjust(left=.17,right=.98,bottom=.07,top=.98,hspace=.5,wspace=.16)
fig.legend([Line2D([],[],marker='o',ls='',color='#666666'),Line2D([],[],marker='D',color='#666666',lw=2)],['Observed endpoint ratio','Unshrunk model: binned predictions'],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.58,.005),fontsize=12)
for ext in ['png','pdf','svg']:fig.savefig(H/f'round10_endpoint_ratio_vs_similarity.{ext}',dpi=180,bbox_inches='tight')
factors=P/base;qs=np.quantile(factors,[0,.05,.5,.95,1]);record={'s':s,'beta_cell_raw':float(beta[0]),'beta_drug_raw':float(beta[1]),'beta_standardized':(beta*scale).tolist(),'ridge_penalty':0,'coefficient_bounds':None,'optimizer_start_objectives':starts,'sum_first10_kernel':float(ksum),'correction_factor_quantiles':dict(zip(['min','p05','median','p95','max'],map(float,qs))),'negative_endpoint_gains':int((G<0).sum()),'endpoint_definition':'I at round10 minus I at baseline, verified against measured curves; all signed values retained.','fit':'Least squares on signed endpoint gains, equal group/burn-in weights; coverage frozen at staged fit. No ridge penalty or coefficient bounds. Group-total normalization retained.','plot':'PRnet minimum-pilot similarity versus observed endpoint gain / coverage-predicted endpoint gain. Binned model predictions summarize the joint normalized fit, not separately fitted marginal curves.','limits':['Endpoint fitting does not use fitted trajectory amplitudes as targets.','Ratio visualization does not imply equal ratio-error weighting: endpoint-error objective weights ratio residuals by squared baseline gain.','Coverage parameters fitted on full data remain frozen in beta CV; validation is conditional.','Group-total normalization prevents repair of group-level baseline errors.','Burn-ins overlap; no independent-validation claim.']}
(H/'FIT.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2));print(m.to_string(index=False))
