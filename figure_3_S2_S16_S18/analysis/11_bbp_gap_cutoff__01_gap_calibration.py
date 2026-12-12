#!/usr/bin/env python3
"""MP/Wishart-calibrated eigengaps; no desired spike-count target."""
from pathlib import Path
import json,hashlib,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_gap_cutoff_20261105'; T=W/'tables'
P=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
OLD=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
N=5868; PGRID=[1700,1800,1900,2000]; B=2000; SCAN=150; SEED=20261105

def simulate(p):
    start=time.time(); rng=np.random.default_rng(SEED+100000*p)
    rows=[]
    for b in range(B):
        # Real Wishart eigenvalues via the exact beta=1 Laguerre bidiagonal model.
        d=np.sqrt(rng.chisquare(N-np.arange(p)))
        ell=np.sqrt(rng.chisquare(np.arange(p-1,0,-1)))
        diagonal=d*d; diagonal[1:]+=ell*ell
        offdiag=d[:-1]*ell
        ev=eigh_tridiagonal(diagonal,offdiag,eigvals_only=True,select='i',
            select_range=(p-SCAN-1,p-1),check_finite=False,lapack_driver='stebz')[::-1]/N
        gaps=ev[:-1]-ev[1:]
        rows.append(dict(p=p,draw=b,max_gap=float(gaps.max()),max_gap_rank=int(gaps.argmax()+1),
            largest_eigenvalue=float(ev[0]),trace=float(diagonal.sum()/N)))
    frame=pd.DataFrame(rows)
    trace_se=np.sqrt(2*p/(N*B))
    assert abs(frame.trace.mean()-p)<5*trace_se
    edge=(1+np.sqrt(p/N))**2
    assert frame.largest_eigenvalue.mean()<edge
    frame.to_csv(T/f'null_p{p}.csv.gz',index=False)
    print(f'Wishart p={p}: {B} draws, gap q99={frame.max_gap.quantile(.99):.6f}, elapsed={time.time()-start:.1f}s',flush=True)
    return frame

def main():
    start=time.time()
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('fork')) as pool:
        sims=pd.concat(pool.map(simulate,PGRID),ignore_index=True)
    summaries=[]
    for p,z in sims.groupby('p'):
        row=dict(p=int(p),n=N,draws=B,scan_gaps=SCAN,gap_q95=float(z.max_gap.quantile(.95)),
            gap_q975=float(z.max_gap.quantile(.975)),gap_q99=float(z.max_gap.quantile(.99)),
            mean_largest=float(z.largest_eigenvalue.mean()),mp_edge_unit=(1+np.sqrt(p/N))**2,
            mean_trace=float(z.trace.mean()),max_selected_gap_rank=int(z.max_gap_rank.max()))
        # Quantile Monte Carlo sensitivity uses the two preassigned simulation halves.
        row['gap_q99_first_half']=float(z.iloc[:B//2].max_gap.quantile(.99))
        row['gap_q99_second_half']=float(z.iloc[B//2:].max_gap.quantile(.99))
        summaries.append(row)
    calibration=pd.DataFrame(summaries).sort_values('p')
    calibration.to_csv(T/'null_gap_calibration.csv',index=False)
    D=pd.read_csv(P/'edge_only/tables/spike_counts.csv')
    S=pd.concat([pd.read_csv(OLD/'tables/dense_spectra.csv.gz')[['matrix_id','rank','eigenvalue']],
        pd.read_csv(P/'clean_400/tables/spectra_400.csv.gz')],ignore_index=True)
    groups={key:z.sort_values('rank').eigenvalue.to_numpy() for key,z in S.groupby('matrix_id')}
    rows=[]; gaprows=[]
    for row in D.itertuples():
        e=groups[row.matrix_id]; p=len(e); edge=row.mp_edge
        assert min(PGRID)<=p<=max(PGRID)
        k_mp=int((e>edge).sum()); assert k_mp<=SCAN
        tau=edge/(1+np.sqrt(p/N))**2
        gaps=e[:SCAN]-e[1:SCAN+1]
        midpoint=np.sqrt(e[:SCAN]*e[1:SCAN+1])
        rec=dict(matrix_id=row.matrix_id,target_umi=row.target_umi,U=row.U,replicate=row.replicate,
            n=N,p_positive=p,mp_edge=edge,mp_scale=tau,n_mp=k_mp)
        for suffix,column in [('95','gap_q95'),('975','gap_q975'),('99','gap_q99'),
            ('99a','gap_q99_first_half'),('99b','gap_q99_second_half')]:
            noise_gap=float(np.interp(p,calibration.p,calibration[column])*tau)
            candidates=np.flatnonzero((gaps>noise_gap)&(midpoint>edge))
            # Abstain if no observed gap meets the criterion; no largest-gap fallback.
            if len(candidates):
                k=int(candidates[-1]); selected=k+1; cutoff=float(midpoint[k])
                rec.update({f'raw_k_{suffix}':selected,f'raw_cutoff_{suffix}':cutoff,
                    f'raw_gap_{suffix}':float(gaps[k]),f'raw_excess_{suffix}':cutoff-edge})
                assert cutoff>edge and selected<=k_mp
            else:
                rec.update({f'raw_k_{suffix}':0,f'raw_cutoff_{suffix}':np.nan,
                    f'raw_gap_{suffix}':np.nan,f'raw_excess_{suffix}':np.nan})
            rec[f'noise_gap_{suffix}']=noise_gap
        for j in range(SCAN):
            gaprows.append(dict(matrix_id=row.matrix_id,rank=j+1,eigenvalue=e[j],next_eigenvalue=e[j+1],
                gap=gaps[j],gap_midpoint=midpoint[j],mp_edge=edge,noise_gap_q99=rec['noise_gap_99'],
                eligible=bool(midpoint[j]>edge),qualifying=bool(midpoint[j]>edge and gaps[j]>rec['noise_gap_99'])))
        rows.append(rec)
    R=pd.DataFrame(rows)
    R.to_csv(T/'raw_gap_cutoffs.csv',index=False)
    pd.DataFrame(gaprows).to_csv(T/'gap_diagnostics.csv.gz',index=False)
    # Keep only the top 150 for classification diagnostics; dense sources stay in their existing directories.
    S.loc[S['rank'].le(SCAN)].to_csv(T/'leading_spectra.csv.gz',index=False)
    assert len(R)==136 and (R.raw_k_99>0).all()
    assert (R.raw_cutoff_99>R.mp_edge).all()
    manifest=dict(n=N,p_grid=PGRID,simulations_per_dimension=B,scan_gaps=SCAN,seed_base=SEED,
        simulation='Exact real Wishart eigenvalues via Dumitriu–Edelman beta=1 bidiagonal Laguerre model; unit scale, then rescaled by fitted MP tau2.',
        gap_rule='Largest rank whose adjacent eigenvalue difference exceeds the simulated 99th percentile of the maximum among the first 150 noise gaps and whose geometric midpoint exceeds the smoothed MP edge.',
        cutoff='Geometric midpoint of the selected observed gap. No fixed percentage margin; no desired rank or count target.',
        sensitivities=['97.5% and 95% maximum-gap quantiles','99% Monte Carlo halves'],
        limitation='Model-based noise benchmark, not RNA FDR control or proof of biological identity. Existing normalization, sparsity and MP misspecification remain relevant.',
        sources=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in [
            P/'edge_only/tables/spike_counts.csv',OLD/'tables/dense_spectra.csv.gz',P/'clean_400/tables/spectra_400.csv.gz']],
        references=['https://arxiv.org/abs/math-ph/0206043','https://arxiv.org/abs/1104.2677'],
        elapsed_seconds=time.time()-start)
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(calibration.to_string(index=False),flush=True)
    print(R.groupby('target_umi')[['raw_k_99','raw_k_95','n_mp','raw_cutoff_99']].mean().to_string(),flush=True)
    print('RAW GAP CALIBRATION COMPLETE',flush=True)

if __name__=='__main__':main()
