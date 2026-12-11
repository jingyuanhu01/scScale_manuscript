from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent;B=H.parent;F=B/'06_final_model_20261115'
s=239.38
z=np.load(F/'design_features.npz');ids=z['trajectory_id'].astype(str);Y=z['delta_I'][:,:10]
meta=pd.read_csv(F/'predictions.csv');meta=meta[meta.step.eq(1)].set_index('trajectory_id').loc[ids]
assert len(ids)==384 and Y.shape==(384,10)
# Recover the actual count arrays from the saved reciprocal coverage features.
counts=(1/z['coverage'][:,0,:,1:]-1)*1000
assert np.all(counts>=-1e-8)
counts=np.maximum(counts,0)
# Independently verify the count proxies against canonical pilot memberships.
pilot=pd.read_csv(B/'02_simulation_design/design/burnin_combinations.csv')
mem=pd.concat([pd.read_csv(B/p) for p in ['02_simulation_design/design/trajectory_combinations.csv','16_old_old_replicate/trajectory_combinations.csv','04_trajectory_expansion/trajectory_combinations.csv']])
panel=np.load('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1/prepared/panel.npz');li=panel['line'];di=panel['drug']
proxies=[]
for i,tid in enumerate(ids):
 bid=meta.loc[tid,'burn_id'];p=pilot[pilot.burn_id.eq(bid)];c=np.zeros(len(li));c[p.pair_id.to_numpy()]=p.unique_cells.to_numpy();targets=mem[mem.trajectory_id.eq(tid)].pair_id.to_numpy();assert len(targets)==10
 lc=np.bincount(li,weights=c);dc=np.bincount(di,weights=c)
 direct=np.array([lc[li[targets]].mean(),dc[di[targets]].mean()]);np.testing.assert_allclose(direct,counts[i].mean(0),atol=1e-8)
 proxies.append(direct)
proxies=np.array(proxies);N=np.arange(10)*100.;k=np.log1p(100/((N+s)*(N+s+101)));raw=Y@k/(k@k);C=np.maximum(raw,0)
r=pd.DataFrame({'trajectory_id':ids,'burn_id':meta.burn_id.to_numpy(),'group':meta.group.to_numpy(),'Ncell':proxies[:,0],'Ndrug':proxies[:,1],'first_round_delta_I':Y[:,0],'amplitude':C,'unconstrained_amplitude':raw,'amplitude_at_zero':raw<=0,'fit_SSE':np.sum((Y-C[:,None]*k)**2,axis=1)})
for g,cols in [('new_line_new_drug',['Ncell','Ndrug']),('new_line_old_drug',['Ncell']),('old_line_new_drug',['Ndrug'])]:
 assert np.allclose(r.loc[r.group.eq(g),cols],0)
r.to_csv(H/'trajectory_coverage_amplitude.csv',index=False)
groups=['new_line_new_drug','new_line_old_drug','old_line_new_drug','old_line_old_drug','random'];labels=['New line / new drug','New line / old drug','Old line / new drug','Old line / old drug','Random'];colors=['#8C3F8D','#D58A18','#2878B5','#555555','#16816D']
plt.rcParams.update({'font.size':15,'axes.labelsize':17,'xtick.labelsize':14,'ytick.labelsize':14,'legend.fontsize':13,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(12,9),sharex='col',sharey='row')
for row,response in enumerate(['first_round_delta_I','amplitude']):
 for col,feature in enumerate(['Ncell','Ndrug']):
  ax=axes[row,col]
  for g,color in zip(groups,colors):
   q=r[r.group.eq(g)];ax.scatter(q[feature],q[response],s=23,color=color,alpha=.5,edgecolors='none',zorder=3)
  ax.axhline(0,color='#999999',lw=.7);ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.12);ax.ticklabel_format(axis='x',style='sci',scilimits=(4,4),useMathText=True)
  if row==1:ax.set_xlabel('Pilot '+('$N_{\\mathrm{cell}}$' if col==0 else '$N_{\\mathrm{drug}}$')+' (cells)')
  if col==0:ax.set_ylabel('First-round $\\Delta I$' if row==0 else 'Fitted amplitude $C$')
  if row==0:ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3),useMathText=True)
fig.legend([Line2D([],[],marker='o',ls='',color=c,markersize=7) for c in colors],labels,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.53,.005))
fig.tight_layout(rect=[0,.12,1,1],h_pad=1.7,w_pad=1.5)
for ext in ['png','pdf','svg']:fig.savefig(H/f'coverage_vs_deltaI_and_amplitude.{ext}',dpi=190)
# Descriptive pooled and within-burn-in rank associations, without iid p-values.
rows=[]
for x in ['Ncell','Ndrug']:
 for y in ['first_round_delta_I','amplitude']:
  for group in ['all']+groups:
   q=r if group=='all' else r[r.group.eq(group)]
   if q[x].nunique()<2 or q[y].nunique()<2:rho=None;adjusted=None
   else:
    rho=float(spearmanr(q[x],q[y]).statistic)
    ranks=q[[x,y]].rank();center=ranks-ranks.groupby(q.burn_id).transform('mean')
    adjusted=float(pearsonr(center[x],center[y]).statistic) if (center.std()>0).all() else None
   rows.append(dict(group=group,predictor=x,response=y,n=len(q),spearman_rho=rho,burnin_adjusted_rank_correlation=adjusted))
pd.DataFrame(rows).to_csv(H/'descriptive_associations.csv',index=False)
summary=r.groupby('group').agg(n=('trajectory_id','size'),median_Ncell=('Ncell','median'),median_Ndrug=('Ndrug','median'),median_first_delta=('first_round_delta_I','median'),median_amplitude=('amplitude','median'),zero_amplitudes=('amplitude_at_zero','sum'));summary.to_csv(H/'group_summary.csv')
record={'s_fixed':s,'fit_rounds':10,'trajectories':len(r),'burnins':r.burn_id.nunique(),'zero_amplitudes':int((C==0).sum()),'proxy':'Pilot-only total counts for each targeted cell line/drug, averaged over the 10 equally weighted target combinations. Count arrays independently checked against pilot memberships.','amplitude':'Separate nonnegative C per trajectory using the common mixture kernel log1p(100/((N+239.38)*(N+340.38))), N=0..900. Signed increments retained. Includes old/old as a descriptive projection onto the common kernel, not a validated old/old decay law.','interpretation':'Pooled and within-burn-in rank correlations are descriptive; overlapping data and correlated predictors prevent causal interpretation. The fitted amplitudes include round 1 and are not independent confirmation of its relationship.','sources':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [F/'design_features.npz',F/'predictions.csv',B/'02_simulation_design/design/burnin_combinations.csv']}}
(H/'MANIFEST.json').write_text(json.dumps(record,indent=2)+'\n')
print(summary.to_string());print(pd.DataFrame(rows).query("group == 'all'").to_string(index=False))
