#!/usr/bin/env python3
from pathlib import Path
import json
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse,linalg
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--source',default=Path(__file__).resolve().parent/'data/COMBAT-CITESeq-DATA.h5ad',type=Path)
parser.add_argument('--output',default=Path(__file__).resolve().parent/'intermediate',type=Path)
args=parser.parse_args()
W=args.output;W.mkdir(parents=True,exist_ok=True)
S=args.source
PARENT=Path(__file__).resolve().parent
RATES=[.1,.2,.35,.5,.7,.85,1.]
SEED=20261027
out=W;out.mkdir(exist_ok=True)
sample='H00067-Ha001E-PBGa';donor='H00067'
a=ad.read_h5ad(S,backed='r');inds=np.flatnonzero(a.obs.scRNASeq_sample_ID.astype(str).to_numpy()==sample)
obs=a.obs.iloc[inds].copy();var=a.var.copy();raw=sparse.csr_matrix(a.layers['raw'][inds,:]);a.file.close()
mask=var.feature_types.astype(str).eq('Gene Expression').to_numpy();raw=raw[:,mask].astype(np.int32);genes=var.index.to_numpy()[mask]
assert len(obs)==11717 and obs.COMBAT_ID.astype(str).nunique()==1
assert np.all(raw.data>=0)
totals=np.asarray(raw.sum(1)).ravel();keep=totals>0;raw=raw[keep].tocsr();obs=obs.iloc[np.flatnonzero(keep)];totals=totals[keep]
subset_seed=20261028
selected=np.sort(np.random.default_rng(subset_seed).choice(raw.shape[0],4000,replace=False))
raw=raw[selected].tocsr();obs=obs.iloc[selected].copy();totals=totals[selected]
pd.DataFrame({'source_cell_index':inds[keep][selected]}).to_csv(out/'cell_indices.csv',index=False);n=raw.shape[0]
assert n==4000
# Reuse the original fixed gene list; record variance only for provenance.
def normalize(c):
 t=np.asarray(c.sum(1)).ravel();factor=np.divide(1e4,t,out=np.zeros(len(t)),where=t>0)
 z=c.astype(float).multiply(factor[:,None]).tocsr();z.data=np.log1p(z.data);return z
z=normalize(raw);mean=np.asarray(z.mean(0)).ravel();variance=np.asarray(z.power(2).mean(0)).ravel()-mean**2
detected=np.asarray((raw>0).sum(0)).ravel();variance[detected<10]=-np.inf
original_genes=pd.read_csv(PARENT/'genes.csv')
idx=pd.Index(genes).get_indexer(original_genes.gene);assert np.all(idx>=0);p=len(idx)
assert p==2000
pd.DataFrame({'gene':genes[idx],'source_index':idx,'full_depth_log_variance':variance[idx],'detected_cells':detected[idx]}).to_csv(out/'genes.csv',index=False)
def scaled(c):
 x=normalize(c)[:,idx].toarray();x-=x.mean(0);sd=x.std(0,ddof=1);sd[sd<1e-12]=1;x/=sd
 return x
full=scaled(raw);cov=full.T@full/n
v,u=linalg.eigh(cov,check_finite=False);v=v[::-1];u=u[:,::-1];tol=max(v[0],1)*p*np.finfo(float).eps;v[np.abs(v)<tol]=0
pd.DataFrame({'rank':np.arange(1,p+1),'eigenvalue':v}).to_csv(out/'spectrum_f1.00.csv',index=False)
ref=u[:,:10];np.savez_compressed(out/'reference.npz',directions=ref,eigenvalues=v)
meta={'source':str(S),'source_layer':'raw','sample':sample,'donor':donor,'selection_rule':'Same healthy donor; fixed uniform 4,000-cell subset without replacement; no expression or cell-type selection','cell_subset_seed':subset_seed,'feature_selection_source':str(PARENT/'genes.csv'),'n':n,'p':p,'n_rna_source_features':raw.shape[1],'median_total_rna_UMI':float(np.median(totals)),'channels':sorted(obs.Channel_ID.astype(str).unique().tolist()),'preprocessing':'All-RNA CP10K; log1p; reuse the original 2,000 genes selected in the full 11,717-cell analysis; fix genes and selected 4,000 cells across depths; center and divide by sample SD at each depth; no clipping, Seurat, Scanpy or batch correction','covariance_denominator':'n','q_calibration':'scScale fixed-reference definition: max(projected variance/tau2_fixed_residual - 1,0); residual variance after removing 10 fixed full-depth directions','rank_q':10,'rates':RATES,'replicates_below_full':3,'full_depth_replicates':1,'seed':SEED,'umi_unit':'Median total RNA UMI/cell, before gene selection','zero_total_cells_removed':int(np.sum(~keep))}
(out/'methods.json').write_text(json.dumps(meta,indent=2)+'\n')
rows=[];depths=[]
for rate in RATES:
 for rep in ([1] if rate==1 else [1,2,3]):
  seed=SEED+round(rate*1000)*10+rep;rng=np.random.default_rng(seed)
  if rate==1:c=raw;x=full
  else:
   c=raw.copy();c.data=rng.binomial(c.data,rate).astype(np.int32);c.eliminate_zeros();x=scaled(c)
  t=np.asarray(c.sum(1)).ravel();U=float(np.median(t));projections=x@ref;pv=np.sum(projections**2,axis=0)/n
  residual=max(float(np.sum(x*x)-np.sum(projections**2)),0);tau=residual/(n*(p-10));q=np.maximum(pv/tau-1,0)
  for k in range(10):rows.append(dict(fraction=rate,replicate=rep,seed=seed,U=U,component=k+1,projected_variance=pv[k],tau2_fixed_residual=tau,q_X=q[k]))
  depths.append(dict(fraction=rate,replicate=rep,U=U,zero_total_cells=int(np.sum(t==0))))
  if rep==1 and rate in [.1,.35] :
   eig=linalg.eigvalsh(x.T@x/n,check_finite=False)[::-1];eig[np.abs(eig)<max(eig[0],1)*p*np.finfo(float).eps]=0
   pd.DataFrame({'rank':np.arange(1,p+1),'eigenvalue':eig}).to_csv(out/f'spectrum_f{rate:.2f}.csv',index=False)
  print(rate,rep,'U',U,'q1',round(q[0],3),flush=True)
pd.DataFrame(rows).to_csv(out/'calibration.csv',index=False);pd.DataFrame(depths).to_csv(out/'depths.csv',index=False)
print(json.dumps(meta,indent=2),flush=True)
