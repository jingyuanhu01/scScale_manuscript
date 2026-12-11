from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import spearmanr,pearsonr
H=Path(__file__).resolve().parent;B=H.parent;out=[];metrics=[]
for method,folder in [('maximum','25_prnet_nearest_similarity_20261116'),('minimum','26_prnet_min_similarity_20261116')]:
 r=pd.read_csv(B/folder/'trajectory_predictions.csv')
 for g,q in r.groupby('group'):
  for f in ['similarity_cell','similarity_drug']:
   y=q.round10_endpoint_ratio
   if q[f].std()<1e-10:rho=None;within=None
   else:
    rho=float(spearmanr(q[f],y).statistic);rank=q[[f,'round10_endpoint_ratio']].rank();a=rank-rank.groupby(q.burn_id).transform('mean');within=float(pearsonr(a[f],a.round10_endpoint_ratio).statistic) if a[f].std()>1e-10 else None
   out.append(dict(method=method,group=g,feature=f,pooled_spearman=rho,burnin_adjusted_rank_correlation=within))
 m=pd.read_csv(B/folder/'endpoint_metrics.csv')
 for g in m.group.unique():
  v=m[m.group.eq(g)].set_index('model').within_group_endpoint_RMSE
  metrics.append(dict(method=method,group=g,training_improvement_pct=100*(1-v.beta_full_fit/v.coverage),heldout_improvement_pct=100*(1-v.beta_heldout/v.coverage)))
pd.DataFrame(out).to_csv(H/'group_correlations_comparison.csv',index=False);pd.DataFrame(metrics).to_csv(H/'prediction_comparison.csv',index=False);print(pd.DataFrame(out).to_string(index=False));print(pd.DataFrame(metrics).to_string(index=False))
