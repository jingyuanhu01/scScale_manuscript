"""Matched task extraction from fixed scGPT embeddings and MVC binned predictions."""
import os,sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';SOURCE=ROOT/'jingyuan/figure3_scvi';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained')
sys.path.insert(0,str(SOURCE/'code'))
from common import original,basis,NATIVE,SEED

def main(index):
 row=pd.read_csv(W/'views.csv').iloc[index];out=STORE/'outputs'/row.cohort/row.view_id
 if (out/'FEATURES_SUCCESS').exists():return
 assert (out/'SUCCESS.json').exists();data=np.load(out/'inference.npz',allow_pickle=True);z=data['latent'];expression=data['predicted_bins'];genes=np.asarray(data['gene'],dtype=str)
 meta=pd.read_csv(SOURCE/'inputs'/row.cohort/'metadata.csv.gz');assert np.array_equal(data['cell_id'],meta.cell_id.astype(str))
 if row.cohort=='native':
  print('FEATURE_STAGE',index,'clustering',flush=True)
  clusters=KMeans(n_clusters=5,n_init=100,random_state=SEED+2200).fit_predict(z);cl=basis(np.eye(5)[clusters],4)
  print('FEATURE_STAGE',index,'pseudotime',flush=True)
  dpt=original('01_information_scaling','03_generate_pseudotime_representations.py','original_dpt')
  root=pd.read_csv(NATIVE/'03_pseudotime_representations/03_representation_summary.csv').root_cell.iloc[0];root_index=int(np.flatnonzero(meta.cell_id.astype(str).to_numpy()==str(root))[0])
  pt=dpt.diffusion_pseudotime(z,root_index);ptbasis,_=dpt.spline_representation(pt)
  print('FEATURE_STAGE',index,'network',flush=True)
  graphmod=original('01_information_scaling','04_generate_network_representations.py','original_network')
  # The decoder predicts 51-bin expression values, not count rates. No count normalization/log is appropriate.
  adjusted=graphmod.donor_standardize(expression,meta.Donor.astype(str).to_numpy());graph=adjusted.T@adjusted/(len(meta)-meta.Donor.nunique());graph=(graph+graph.T)/2;np.fill_diagonal(graph,0)
  ev,vec=eigsh(graph.astype('float64'),k=8,which='LM',tol=1e-6,v0=np.linspace(1,2,len(genes)));vec=vec[:,np.argsort(abs(ev))[::-1]];vec-=vec.mean(0);net=np.linalg.qr(vec,mode='reduced')[0]
  print('FEATURE_STAGE',index,'latent_subspace',flush=True)
  latent=basis(z,30)
  np.savez_compressed(out/'features.npz',clusters=clusters,clustering=cl,pseudotime=pt,pseudotime_basis=ptbasis.T,network=net,edges=graph[np.triu_indices(len(genes),1)],latent=latent,gene=genes)
  for task,values,entities in [('clustering',cl,meta.cell_id),('pseudotime',ptbasis.T,meta.cell_id),('network',net,genes),('latent',latent,meta.cell_id)]:
   t=pd.DataFrame(values.T,columns=np.asarray(entities,dtype=str));t.insert(0,'dimension',[f'dimension_{i+1}' for i in range(values.shape[1])]);t.to_csv(out/f'{task}_representation.csv.gz',index=False)
  if row.design=='snapshot':
   import anndata as ad,scanpy as sc
   a=ad.AnnData(X=z);sc.pp.neighbors(a,n_neighbors=30,use_rep='X',metric='cosine',random_state=int(row.thinning_seed));sc.tl.umap(a,min_dist=.3,spread=1,random_state=int(row.thinning_seed));np.save(out/'umap.npy',a.obsm['X_umap'])
 else:
  panel=pd.read_csv(SOURCE/'inputs/network/frozen_network_nodes.csv');panel=panel[panel.gene.isin(genes)].copy();idx=pd.Index(genes).get_indexer(panel.gene);v=expression[:,idx].astype('float64');v-=v.mean(0);sd=v.std(0);assert (sd>0).all();v/=sd
  c=np.clip(np.cov(v,rowvar=False,ddof=1),-1,1);np.fill_diagonal(c,0);np.save(out/'panel_correlation.npy',c);panel.to_csv(out/'panel_nodes.csv',index=False)
 (out/'FEATURES_SUCCESS').write_text('finite matched task features\n');print('FEATURES_COMPLETE',index,row.cohort,row.view_id,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--index',type=int);a=p.parse_args();main(a.index if a.index is not None else int(os.environ['SLURM_ARRAY_TASK_ID']))
