#!/usr/bin/env python3
"""Five pre-specified binomial thinnings at target 400 HVG UMIs/cell."""
from pathlib import Path
import gzip, hashlib, json, time
import numpy as np
import pandas as pd
from scipy import sparse, linalg
from scipy.io import mmread

ROOT = Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W = ROOT/'jingyuan/tcell_conservative_mp_edge_20261105/clean_400'
SOURCE = ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
EXPECTED = 'b31b2855904e99e937336caa4e1f25277ec495b54b7c7c33444cc2bf66ec8549'
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EXPECTED
with gzip.open(SOURCE, 'rb') as f:
    counts = mmread(f).T.tocsr().astype(np.int32)
assert counts.shape == (5868, 2000)
assert np.median(np.asarray(counts.sum(1)).ravel()) == 881
rows, spectra = [], []
for rep in range(1, 6):
    start = time.time()
    seed = 20261105 + 10000 * rep
    current = counts.copy()
    current.data = np.random.default_rng(seed).binomial(current.data, 400/881).astype(np.int32)
    current.eliminate_zeros()
    total = np.asarray(current.sum(1)).ravel().astype(float)
    scales = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
    x = (sparse.diags(scales) @ current.astype(np.float32)).tocsr()
    x.data = np.log1p(x.data)
    x = x.toarray().astype(float)
    x -= x.mean(0)
    sd = x.std(0, ddof=1)
    active = int((sd > 1e-12).sum())
    sd[sd < 1e-12] = 1.
    x /= sd
    ev = linalg.eigh(x.T @ x / len(x), eigvals_only=True, check_finite=False)[::-1]
    tol = max(float(ev[0]), 1) * len(ev) * np.finfo(float).eps
    ev = ev[ev > tol]
    ident = f'u0400_r{rep}'
    rows.append(dict(matrix_id=ident, target_umi=400, U=float(np.median(total)),
        replicate=rep, seed=seed, fraction=400/881, n=len(x), p_original=2000,
        p_positive=len(ev), active_genes=active, zero_umi_cells=int((total==0).sum())))
    spectra.append(pd.DataFrame(dict(matrix_id=ident, rank=np.arange(1,len(ev)+1), eigenvalue=ev)))
    print(f'{ident}: observed median U={np.median(total):g}, p+={len(ev)}, {time.time()-start:.1f}s', flush=True)
pd.DataFrame(rows).to_csv(W/'tables/matrix_manifest.csv', index=False)
pd.concat(spectra).to_csv(W/'tables/spectra_400.csv.gz', index=False)
(W/'manifest.json').write_text(json.dumps(dict(source=str(SOURCE), source_sha256=EXPECTED,
    n_cells=5868, n_hvgs=2000, original_median_umi=881, target_umi=400,
    fraction=400/881, seeds=[20261105+10000*r for r in range(1,6)],
    displayed_replicate=1, selection='Replicate 1 selected before spectra were computed; no fit-based selection.',
    design='Five independent binomial thinnings of original full matrix; held out of the existing smooth-edge fit.',
    preprocessing='Matches prior sweep: log1p CP10K; centered sample-SD scaled genes; covariance /n; positive-eigenvalue tolerance unchanged.'), indent=2)+'\n')
