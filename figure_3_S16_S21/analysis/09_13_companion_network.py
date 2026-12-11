"""Saved-output task recovery against each seed's full-depth scVI scaling view."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scvi'
def main():
 tasks_only='--tasks-only' in sys.argv
 jobs=pd.read_csv(W/'manifests/jobs.csv');native=jobs[(jobs.cohort=='native')&(jobs.design=='scaling')];rows=[];anchors={}
 for seed,group in native.groupby('training_seed'):
  anchor=group[group.sampling_rate==1];assert len(anchor)==1;anchor=anchor.iloc[0];anchors[str(seed)]=anchor.view_id
  with np.load(W/'outputs/native'/f'{anchor.view_id}_seed{seed}'/'features.npz') as a:
   ref_cl=a['clusters'];ref_pt=a['pseudotime'];assert np.isfinite(ref_pt).all()
   if not tasks_only:ref=a['edges'];assert np.isfinite(ref).all();top=np.argpartition(abs(ref),-10000)[-10000:]
  for r in group.itertuples():
   with np.load(W/'outputs/native'/f'{r.view_id}_seed{seed}'/'features.npz') as a:
    assert np.isfinite(a['pseudotime']).all()
    values={'adjusted_rand_index':adjusted_rand_score(ref_cl,a['clusters']),'pseudotime_spearman':spearmanr(ref_pt,a['pseudotime']).statistic}
    if not tasks_only:
     edges=a['edges'];assert edges.shape==ref.shape and np.isfinite(edges).all();selected=np.argpartition(abs(edges),-10000)[-10000:]
     values['top_edge_overlap_fraction']=len(np.intersect1d(top,selected))/10000
   for metric,value in values.items():
    assert np.isfinite(value)
    if r.view_id==anchor.view_id:assert np.isclose(value,1,atol=1e-12)
    rows.append(dict(view_id=r.view_id,depth_index=r.depth_index,training_seed=seed,metric=metric,value=value))
  print('Finished seed',seed,flush=True)
 raw=pd.DataFrame(rows);raw.to_csv(W/'03_metric_relationship/companion_task_by_view.csv',index=False)
 per_view=raw.groupby(['metric','depth_index','view_id']).agg(value=('value','mean'),training_seed_sd=('value','std')).reset_index()
 summary=per_view.groupby(['metric','depth_index']).agg(value=('value','mean'),thinning_sd=('value','std'),training_seed_sd=('training_seed_sd','mean'),n_thinning=('value','size')).fillna(0)
 if tasks_only:recovery=pd.read_csv(W/'03_metric_relationship/companion_recovery.csv',float_precision='round_trip')
 else:
  original=pd.read_csv(W/'03_metric_relationship/depth_summary.csv',float_precision='round_trip')
  recovery=original[(original.cohort=='native')&(original.design=='scaling')&(original.target=='original_reference')&original.metric.isin(['adjusted_rand_index','pseudotime_spearman','top_edge_overlap_fraction'])].copy()
 assert len(recovery)==36
 before_network=recovery[recovery.metric=='top_edge_overlap_fraction'].copy()
 for idx,row in recovery[recovery.metric.isin(raw.metric.unique())].iterrows():
  for col in ['value','thinning_sd','training_seed_sd','n_thinning']:recovery.loc[idx,col]=summary.loc[(row.metric,row.depth_index),col]
  recovery.loc[idx,'target']='full_depth_scvi_same_seed'
 if tasks_only:pd.testing.assert_frame_equal(before_network,recovery[recovery.metric=='top_edge_overlap_fraction'])
 recovery.to_csv(W/'03_metric_relationship/companion_recovery.csv',index=False)
 if tasks_only:
  receipt=json.loads((W/'manifests/companion_network.json').read_text());receipt['task_reference']='All three recovery metrics use the same-seed full-depth scVI scaling view';receipt['task_metrics']=['adjusted_rand_index','pseudotime_spearman','top_edge_overlap_fraction'];receipt['network_metric_unchanged']=True
  (W/'manifests/companion_network.json').write_text(json.dumps(receipt,indent=2)+'\n');print(summary.to_string(),flush=True);return
 panel=pd.read_csv(W/'inputs/network/frozen_network_nodes.csv');edges=[];counts={}
 for f in [.15,.5,.8,1.]:
  c=np.load(W/'outputs/network'/f'snapshot_f{round(f*100):03d}_seed0'/'panel_correlation.npy');a,b=np.triu_indices(len(c),1);keep=abs(c[a,b])>=.20;counts[str(f)]=int(keep.sum())
  for i,j in zip(a[keep],b[keep]):edges.append(dict(information_fraction=f,source_gene=panel.iloc[i].gene,target_gene=panel.iloc[j].gene,correlation=c[i,j]))
 pd.DataFrame(edges).to_csv(W/'02_mi_level_task_grid/companion_network_edges.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 receipt=dict(task_reference='All three recovery metrics use the same-seed full-depth scVI scaling view',network_reference='full-depth scaling view of scVI, matched training seed',reference_views=anchors,top_edges=10000,native_genes=2000,snapshot_genes=len(panel),full_depth_overlap=1,aggregation='mean across training seeds within each thinning replicate; mean and sample SD across thinning replicates',display_cutoff=.20,opacity='0.15 + 0.70 * clip((abs(r)-0.20)/0.80,0,1)',snapshot_edges=counts,training_rerun=False)
 (W/'manifests/companion_network.json').write_text(json.dumps(receipt,indent=2)+'\n');print(summary.to_string(),flush=True)
if __name__=='__main__':main()
