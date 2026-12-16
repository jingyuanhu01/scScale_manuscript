from pathlib import Path
import time,json,os
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
import cellxgene_census
R=Path('@ROOT@/work/pretraining_cell_scaling')
O=R/'outputs/cell_extension_1600k/retrieval_pilot'; O.mkdir(exist_ok=True)
def log(stage,**kw): print(json.dumps(dict(stage=stage,**kw)),flush=True)
t=time.monotonic()
ref=ad.read_h5ad(R/'data/cell_extension_1600k/seed_0/raw_888000_938000.h5ad')
# Nearby coordinates rather than another globally scattered batch; use saved counts as ground truth.
order=np.argsort(ref.obs.soma_joinid.to_numpy()); expected=ref[order[:2000]].copy()
ids=expected.obs.soma_joinid.to_numpy(dtype=np.int64)
log('reference_loaded',seconds=time.monotonic()-t,cells=len(ids))
with cellxgene_census.open_soma(census_version='2023-05-15',tiledb_config={'sm.compute_concurrency_level':'8','sm.io_concurrency_level':'8'}) as census:
 exp=census['census_data']['homo_sapiens']; var=exp.ms['RNA'].var.read(column_names=['soma_joinid','feature_id']).concat().to_pandas()
 columns=var.set_index('feature_id').loc[expected.var_names,'soma_joinid'].to_numpy(dtype=np.int64)
 lookup=pd.Index(columns)
 log('query_start',seconds=time.monotonic()-t)
 start=time.monotonic(); rr=[];cc=[];vv=[]
 for table in exp.ms['RNA'].X['raw'].read(coords=(ids,np.sort(columns))).tables():
  a=table['soma_dim_0'].to_numpy(); b=table['soma_dim_1'].to_numpy(); v=table['soma_data'].to_numpy()
  rr.append(np.searchsorted(ids,a));cc.append(lookup.get_indexer(b));vv.append(v)
  log('table',nnz=len(v),seconds=time.monotonic()-start)
 if not vv: raise RuntimeError('Empty query')
 x=sparse.coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=expected.shape).tocsr().astype(np.float32)
 assert (x!=expected.X).nnz==0
 expected.X=x;expected.obs_names.name=None;expected.var_names.name=None
 expected.write_h5ad(O/'verified_2000_cells.h5ad',compression='gzip')
 report=dict(cells=2000,query_seconds=time.monotonic()-start,total_seconds=time.monotonic()-t,exact_counts_match=True,method='direct numeric sparse-array read; sorted nearby cell IDs; numeric gene coordinates')
 (O/'result.json').write_text(json.dumps(report,indent=2)+'\n'); log('PASS',**report)
