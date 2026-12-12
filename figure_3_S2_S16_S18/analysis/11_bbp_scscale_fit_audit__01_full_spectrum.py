#!/usr/bin/env python3
"""Compute the original unthinned cohort's full standardized log-RNA spectrum."""
from pathlib import Path
import gzip, json, hashlib
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy import sparse, linalg
R=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=R/'jingyuan/tcell_scscale_fit_audit_20261029'
source=R/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
with gzip.open(source,'rb') as f:counts=mmread(f).T.tocsr().astype(np.int32)
assert counts.shape==(5868,2000)
total=np.asarray(counts.sum(1)).ravel().astype(float)
x=(sparse.diags(np.divide(1e4,total,out=np.zeros_like(total),where=total>0))@counts.astype(np.float32)).tocsr()
x.data=np.log1p(x.data);x=x.toarray().astype(float);x-=x.mean(0)
sd=x.std(0,ddof=1);active=int((sd>1e-12).sum());sd[sd<1e-12]=1.;x/=sd
ev=linalg.eigh(x.T@x/len(x),eigvals_only=True,check_finite=False)[::-1]
tol=max(float(ev[0]),1)*len(ev)*np.finfo(float).eps
ev[np.abs(ev)<tol]=0
pd.DataFrame({'rank':np.arange(1,len(ev)+1),'eigenvalue':ev}).to_csv(W/'tables/original_full_spectrum.csv',index=False)
m={'matrix_id':'original_full','fraction':2.,'replicate':1,'median_hvg_umi':float(np.median(total)),
   'n':len(x),'p_original':x.shape[1],'p_positive':int((ev>0).sum()),'active_genes':active,'zero_umi_cells':int((total==0).sum()),
   'source':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
   'preprocessing':'Same existing float32 log1p CP10K, float64 centering, sample-SD feature scaling; covariance divisor n',
   'fraction_note':'fraction=2 is an internal ordering code only: original counts have twice the expected molecules of the 50% query pool; this is not a thinning fraction'}
pd.DataFrame([m]).to_csv(W/'tables/original_full_manifest.csv',index=False)
(W/'provenance/full_matrix.json').write_text(json.dumps(m,indent=2)+'\n')
print(json.dumps(m,indent=2),flush=True)
