"""Full-depth scGPT task recovery and own-reference MI."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';SOURCE=ROOT/'jingyuan/figure3_scvi';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained')
sys.path.insert(0,str(SOURCE/'code'))
from common import original,norm,NATIVE,BASE

def network_reference(native):
 anchor=native[native.sampling_rate==1]
 assert len(anchor)==1, 'Require one full-depth scaling view'
 view_id=anchor.iloc[0].view_id
 with np.load(STORE/'outputs/native'/view_id/'features.npz') as f:
  genes=f['gene'];edges=f['edges'];assert np.isfinite(edges).all()
  top=np.argpartition(abs(edges),-10000)[-10000:]
 return view_id,genes,top

def update_network_only():
 views=pd.read_csv(W/'views.csv');native=views[(views.cohort=='native')&(views.design=='scaling')]
 anchor,genes,top=network_reference(native)
 for name in ['metrics_by_view.csv','recovery.csv']:
  backup=W/(name.removesuffix('.csv')+'_count_reference.csv')
  if not backup.exists():backup.write_bytes((W/name).read_bytes())
 raw=pd.read_csv(W/'metrics_by_view.csv',float_precision='round_trip');mask=raw.metric=='top_edge_overlap_fraction';before=raw[~mask].copy()
 for row in native.itertuples():
  with np.load(STORE/'outputs/native'/row.view_id/'features.npz') as f:
   assert np.array_equal(genes,f['gene']) and np.isfinite(f['edges']).all()
   query_top=np.argpartition(abs(f['edges']),-10000)[-10000:]
  raw.loc[mask&(raw.view_id==row.view_id),'value']=len(np.intersect1d(top,query_top))/10000
 pd.testing.assert_frame_equal(before,raw[~mask]);assert raw.loc[mask&(raw.view_id==anchor),'value'].item()==1
 summary=pd.read_csv(W/'recovery.csv',float_precision='round_trip');previous=summary[summary.metric!='top_edge_overlap_fraction'].copy()
 grouped=raw[mask].groupby('depth_index').value.agg(['mean','std']).fillna(0)
 for idx,row in summary[summary.metric=='top_edge_overlap_fraction'].iterrows():
  summary.loc[idx,['value','thinning_sd']]=grouped.loc[row.depth_index,['mean','std']].to_numpy()
 pd.testing.assert_frame_equal(previous,summary[summary.metric!='top_edge_overlap_fraction'])
 raw.to_csv(W/'metrics_by_view.csv',index=False);summary.to_csv(W/'recovery.csv',index=False)
 receipt=dict(reference='full-depth scGPT scaling view',reference_view_id=anchor,genes=len(genes),top_edges=10000,ranking='absolute correlation; pair identity without sign',full_depth_overlap=1.0,other_recovery_metrics_unchanged=True,model_inference_rerun=False)
 (W/'NETWORK_REFERENCE.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(summary[summary.metric=='top_edge_overlap_fraction'].to_string(index=False),flush=True)

def update_tasks_only():
 views=pd.read_csv(W/'views.csv');native=views[(views.cohort=='native')&(views.design=='scaling')];anchor=native[native.sampling_rate==1];assert len(anchor)==1;anchor=anchor.iloc[0].view_id
 with np.load(STORE/'outputs/native'/anchor/'features.npz') as f:cl=f['clusters'];pt=f['pseudotime']
 raw=pd.read_csv(W/'metrics_by_view.csv',float_precision='round_trip');network=raw[raw.metric=='top_edge_overlap_fraction'].copy()
 for row in native.itertuples():
  with np.load(STORE/'outputs/native'/row.view_id/'features.npz') as f:values={'adjusted_rand_index':adjusted_rand_score(cl,f['clusters']),'pseudotime_spearman':spearmanr(pt,f['pseudotime']).statistic}
  for metric,value in values.items():
   assert np.isfinite(value)
   if row.view_id==anchor:assert np.isclose(value,1,atol=1e-12)
   raw.loc[(raw.metric==metric)&(raw.view_id==row.view_id),'value']=value
 pd.testing.assert_frame_equal(network,raw[raw.metric=='top_edge_overlap_fraction'])
 summary=pd.read_csv(W/'recovery.csv',float_precision='round_trip');network_summary=summary[summary.metric=='top_edge_overlap_fraction'].copy();grouped=raw.groupby(['metric','depth_index']).value.agg(['mean','std']).fillna(0)
 for idx,row in summary[summary.metric!='top_edge_overlap_fraction'].iterrows():summary.loc[idx,['value','thinning_sd']]=grouped.loc[(row.metric,row.depth_index),['mean','std']].to_numpy()
 pd.testing.assert_frame_equal(network_summary,summary[summary.metric=='top_edge_overlap_fraction'])
 raw.to_csv(W/'metrics_by_view.csv',index=False);summary.to_csv(W/'recovery.csv',index=False)
 (W/'TASK_REFERENCE.json').write_text(json.dumps(dict(reference='full-depth scGPT scaling view',reference_view_id=anchor,metrics=['adjusted_rand_index','pseudotime_spearman','top_edge_overlap_fraction'],network_metric_unchanged=True,inference_rerun=False),indent=2)+'\n');print(summary.to_string(index=False),flush=True)

def main():
 views=pd.read_csv(W/'views.csv');native=views[(views.cohort=='native')&(views.design=='scaling')]
 ref=np.load(STORE/'outputs/native/molecular_reference/features.npz');genes=ref['gene'];allgenes=pd.read_csv(SOURCE/'inputs/native/genes.csv').gene;ix=pd.Index(allgenes).get_indexer(genes);assert (ix>=0).all()
 x=sparse.load_npz(SOURCE/'inputs/native/views/molecular_reference.npz');meta=pd.read_csv(SOURCE/'inputs/native/metadata.csv.gz');graphmod=original('01_information_scaling','04_generate_network_representations.py','original_graph')
 # Normalize original counts on the full original gene set, then restrict graph to shared genes.
 adjusted=graphmod.donor_standardize(norm(x),meta.Donor.astype(str).to_numpy())[:,ix];g=adjusted.T@adjusted/(len(meta)-meta.Donor.nunique());original_edges=g[np.triu_indices(len(genes),1)];top=np.argpartition(abs(original_edges),-10000)[-10000:]
 anchor=native[native.sampling_rate==1];assert len(anchor)==1
 with np.load(STORE/'outputs/native'/anchor.iloc[0].view_id/'features.npz') as task_ref:cl=task_ref['clusters'];pt=task_ref['pseudotime']
 global_points=pd.read_csv(BASE/'03_metric_relationship/results/01_global_rna_information/01_global_rna_information_points.csv').set_index('view_id')
 _,network_genes,network_top=network_reference(native);assert np.array_equal(genes,network_genes)
 rows=[];points=[];scvi=[]
 for row in native.itertuples():
  out=STORE/'outputs/native'/row.view_id;assert (out/'FEATURES_SUCCESS').exists();f=np.load(out/'features.npz');assert np.array_equal(genes,f['gene'])
  query_top=np.argpartition(abs(f['edges']),-10000)[-10000:]
  values={'adjusted_rand_index':adjusted_rand_score(cl,f['clusters']),'pseudotime_spearman':spearmanr(pt,f['pseudotime']).statistic,'top_edge_overlap_fraction':len(np.intersect1d(network_top,query_top))/10000}
  for metric,value in values.items():rows.append(dict(view_id=row.view_id,depth_index=row.depth_index,U=row.U,metric=metric,value=value,input_rna_information=float(global_points.loc[row.view_id,'I_empirical'])))
  for task,key in [('latent','latent'),('clustering','clustering'),('pseudotime','pseudotime_basis'),('network','network')]:
   points.append(dict(cohort='native',design='scaling',target='scgpt_reference',task=task,view_id=row.view_id,depth_index=row.depth_index,sampling_rate=row.sampling_rate,umi_replicate=row.umi_replicate,U=row.U,rank=f[key].shape[1],n_entities=len(f[key])))
  for seed in [0,1,2]:
   sf=np.load(SOURCE/'outputs/native'/f'{row.view_id}_seed{seed}'/'features.npz');full=np.zeros((len(allgenes),len(allgenes)));upper=np.triu_indices(len(allgenes),1);full[upper]=sf['edges'];full+=full.T;se=full[np.ix_(ix,ix)][np.triu_indices(len(ix),1)];qt=np.argpartition(abs(se),-10000)[-10000:]
   scvi.append(dict(view_id=row.view_id,depth_index=row.depth_index,training_seed=seed,metric='top_edge_overlap_fraction',value=len(np.intersect1d(top,qt))/10000))
 pd.DataFrame(rows).to_csv(W/'metrics_by_view.csv',index=False);pd.DataFrame(points).to_csv(W/'information_inputs.csv',index=False);pd.DataFrame(scvi).to_csv(W/'scvi_shared_gene_network_metrics.csv',index=False)
 summary=pd.DataFrame(rows).groupby(['metric','depth_index']).agg(value=('value','mean'),thinning_sd=('value','std'),n_thinning=('value','count'),input_rna_information=('input_rna_information','mean'),U=('U','mean')).reset_index().fillna(0);summary.to_csv(W/'recovery.csv',index=False)
 assert len(summary)==36 and np.isfinite(summary.select_dtypes('number')).all().all()
 print('EVALUATED',len(rows),'metrics; shared native network genes',len(genes),flush=True)
if __name__=='__main__':
 if '--tasks-only' in sys.argv:update_tasks_only()
 elif '--network-only' in sys.argv:update_network_only()
 else:main()
