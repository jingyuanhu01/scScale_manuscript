from pathlib import Path
import os,json,argparse
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse
S=Path('@ROOT@/work/pretraining_cell_scaling')
seed=int(os.environ['SLURM_ARRAY_TASK_ID']);D=S/'data/compact_12800k';D.mkdir(exist_ok=True)
out=D/f'sctab_seed{seed}_n12800000_panel.h5ad';mark=D/f'_SUCCESS_seed{seed}'
if mark.exists():raise SystemExit(0)
raw=S/f'nested_raw/seed_{seed}/sctab_seed{seed}_n12800000_raw.h5ad'
a=ad.read_h5ad(raw,backed='r');assert a.shape==(12800000,19331)
genes=pd.read_csv(S/'manifests/pca/sctab_hvg_2000.tsv',sep='\t').feature_id.astype(str)
idx=a.var_names.get_indexer(genes);assert len(idx)==2000 and (idx>=0).all()
parts=[];totals=[]
for start in range(0,len(a),50000):
 block=sparse.csr_matrix(a.X[start:start+50000])
 parts.append(block[:,idx].astype(np.float32));totals.append(np.asarray(block.sum(axis=1)).ravel().astype(np.float32))
 if start%500000==0:print('EXTRACT',seed,start,flush=True)
obs=a.obs.copy();obs['retained_total_umi']=np.concatenate(totals)
panel=ad.AnnData(sparse.vstack(parts,format='csr'),obs=obs,var=a.var.iloc[idx].copy());del parts,totals
tmp=out.with_suffix('.h5ad.tmp');panel.write_h5ad(tmp,compression='gzip');del panel
b=ad.read_h5ad(tmp,backed='r')
assert b.obs_names.equals(a.obs_names) and b.var_names.equals(pd.Index(genes))
for start in range(0,len(a),50000):
 block=sparse.csr_matrix(a.X[start:start+50000])
 assert (b.X[start:start+50000]!=block[:,idx]).nnz==0
 assert np.array_equal(b.obs.retained_total_umi.iloc[start:start+50000].to_numpy(),np.asarray(block.sum(axis=1)).ravel().astype(np.float32))
b.file.close();a.file.close();os.replace(tmp,out)
record=dict(seed=seed,shape=[12800000,2000],source=str(raw),output=str(out),all_panel_counts_verified=True,all_whole_transcriptome_totals_verified=True)
(D/f'validation_seed{seed}.json').write_text(json.dumps(record,indent=2)+'\n');mark.write_text('validated exact training inputs\n');print(json.dumps(record),flush=True)
