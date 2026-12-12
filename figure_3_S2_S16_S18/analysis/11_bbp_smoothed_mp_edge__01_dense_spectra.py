#!/usr/bin/env python3
"""Nested full-count thinnings for a coherent 45--881 UMI spectral sweep."""
from pathlib import Path
import gzip, json, hashlib, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import sparse, linalg
from scipy.io import mmread

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
OLD=ROOT/'jingyuan/tcell_scscale_fit_audit_20261029'
SOURCE=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
TARGETS=np.unique(np.rint(np.r_[np.geomspace(45,881,25),89,441]).astype(int))
SEED=20261029
COUNTS=None

def compute_rep(rep):
    rng=np.random.default_rng(SEED+10000*rep)
    current=COUNTS.copy();previous_fraction=1.;records=[]
    for target in TARGETS[-2::-1]:
        t=time.time();fraction=float(target/881)
        current.data=rng.binomial(current.data,fraction/previous_fraction).astype(np.int32)
        current.eliminate_zeros();previous_fraction=fraction
        total=np.asarray(current.sum(1)).ravel().astype(float)
        scales=np.divide(1e4,total,out=np.zeros_like(total),where=total>0)
        x=(sparse.diags(scales)@current.astype(np.float32)).tocsr()
        x.data=np.log1p(x.data);x=x.toarray().astype(float);x-=x.mean(0)
        sd=x.std(0,ddof=1);active=int((sd>1e-12).sum());sd[sd<1e-12]=1.;x/=sd
        ev=linalg.eigh(x.T@x/len(x),eigvals_only=True,check_finite=False)[::-1]
        tol=max(float(ev[0]),1)*len(ev)*np.finfo(float).eps
        ev=ev[ev>tol]
        ident=f'u{target:04d}_r{rep}'
        pd.DataFrame({'rank':np.arange(1,len(ev)+1),'eigenvalue':ev}).to_csv(W/'intermediate'/f'{ident}_spectrum.csv',index=False)
        records.append(dict(matrix_id=ident,target_umi=int(target),fraction=fraction,replicate=rep,U=float(np.median(total)),n=len(x),p_original=2000,p_positive=len(ev),active_genes=active,zero_umi_cells=int((total==0).sum()),seed=SEED+10000*rep,design='nested thinning of original full counts'))
        print(f'{ident}: actual U={np.median(total):g}, p+={len(ev)}, {time.time()-t:.1f}s',flush=True)
    pd.DataFrame(records).to_csv(W/'tables'/f'manifest_rep{rep}.csv',index=False)
    return records

if __name__=='__main__':
    start=time.time()
    with gzip.open(SOURCE,'rb') as f:COUNTS=mmread(f).T.tocsr().astype(np.int32)
    assert COUNTS.shape==(5868,2000)
    assert np.median(np.asarray(COUNTS.sum(1)).ravel())==881
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('fork')) as pool:
        records=[row for result in pool.map(compute_rep,range(1,6)) for row in result]
    full=pd.read_csv(OLD/'tables/original_full_manifest.csv').iloc[0]
    e=pd.read_csv(OLD/'tables/original_full_spectrum.csv');e=e.loc[e.eigenvalue.gt(0)]
    e.to_csv(W/'intermediate/original_full_spectrum.csv',index=False)
    records.append(dict(matrix_id='original_full',target_umi=881,fraction=1.,replicate=1,U=881.,n=5868,p_original=2000,p_positive=len(e),active_genes=2000,zero_umi_cells=0,seed=0,design='original full matrix; reused verified spectrum'))
    pd.DataFrame(records).sort_values(['target_umi','replicate']).to_csv(W/'tables/matrix_manifest.csv',index=False)
    manifest={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'n_cells':5868,'fixed_hvg_panel':2000,'target_umi_levels':TARGETS.tolist(),'n_levels':len(TARGETS),'replicates':5,'unique_full_depth_matrix':True,'seed_base':SEED,'sampling':'Five independent nested molecule-thinning paths from the original counts. Conditional binomial thinning proceeds from high to low depth. UMI targets set retention target/881; observed medians are retained.','preprocessing':'Same log1p CP10K / sample-SD scaling / covariance divisor n as prior audit; positive-spectrum p convention preserved.','elapsed_seconds':time.time()-start}
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
