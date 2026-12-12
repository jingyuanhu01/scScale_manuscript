#!/usr/bin/env python3
"""PC information on the exact accepted full-count phase-transition sweep."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import gzip, hashlib, importlib.util, json, time
import numpy as np
import pandas as pd
from scipy.io import mmread

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_pc16_32_information_20261105';T=W/'tables'
GAP=ROOT/'jingyuan/tcell_gap_cutoff_20261105'
SOURCE=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
PCA_PATH=ROOT/'jingyuan/tcell_spikes_50_70_20261105/code/01_pilot.py'
INFO_PATH=ROOT/'jingyuan/tcell_rmt_phase_20261028/code/01_compute.py'
NULL_PATH=ROOT/'jingyuan/tcell_spike_information_20261029/code/01_compute.py'
utility=module('pca_utility',PCA_PATH);prior=module('information_utility',INFO_PATH);nullutility=module('null_utility',NULL_PATH)
TARGETS=np.unique(np.rint(np.r_[np.geomspace(45,881,25),89,441]).astype(int))
SEED=20261029;B=100;K=32;REFERENCE_SEED=20260819;PERMUTATION_SEED=20261105+900000
COUNTS=REFERENCE=PERM=SPECTRA=CALLS=None

def analyze(current,ident,target,rep):
    total=np.asarray(current.sum(1)).ravel();U=float(np.median(total))
    expected=CALLS.loc[ident];assert U==float(expected.U)
    ev,v,z=utility.pca(current);ev=ev[:K];v=v[:,:K]
    spec=SPECTRA.loc[ident].sort_values('rank').iloc[:K]
    err=float(np.max(np.abs(ev-spec.eigenvalue.to_numpy())))
    assert np.allclose(ev,spec.eigenvalue,rtol=1e-9,atol=1e-10)
    scores=(z@v)/np.sqrt(len(z)*ev)[None,:]
    orth=float(np.max(np.abs(scores.T@scores-np.eye(K))));assert orth<1e-8
    cross=scores.T@REFERENCE;inc=prior.increments(cross)
    nullcross=(scores.T@PERM).reshape(K,B,8).transpose(1,0,2)
    null=nullutility.null_increments(nullcross)
    full,_=prior.mi(cross);early,_=prior.mi(cross[:15]);block=full-early
    add_error=float(abs(full-inc[:,1].sum()));block_error=float(abs(block-inc[15:,1].sum()))
    assert add_error<1e-8 and block_error<1e-8
    # Independent determinant evaluation validates every cumulative block prefix.
    for k in range(16,33):
        sign,ld=np.linalg.slogdet(np.eye(8)-cross[:k].T@cross[:k]);assert sign>0
        assert abs((-.5*ld-early)-inc[15:k,1].sum())<1e-8
    cumulative_raw=np.cumsum(inc[:,1]);cumulative_null=np.cumsum(null,axis=1)
    block_raw=cumulative_raw[15:]-cumulative_raw[14]
    block_null=cumulative_null[:,15:]-cumulative_null[:,14,None]
    detected=ev>float(expected.gap_cutoff)
    assert np.array_equal(detected,spec.classification.eq('gap_supported_spike').to_numpy())
    assert int(detected.sum())==int(expected.n_gap)
    rows=pd.DataFrame(dict(matrix_id=ident,target_umi=target,U=U,replicate=rep,rank=np.arange(1,K+1),eigenvalue=ev,gap_cutoff=float(expected.gap_cutoff),detected=detected,rho_conditional=inc[:,0],rho_marginal=np.linalg.norm(cross,axis=1),information_raw=inc[:,1],information_null=null.mean(0),information_excess=inc[:,1]-null.mean(0),null_q025=np.quantile(null,.025,axis=0),null_q975=np.quantile(null,.975,axis=0),information_prefix_raw=cumulative_raw,information_prefix_null=cumulative_null.mean(0)))
    rows['information_16_to_rank_raw']=np.r_[np.full(15,np.nan),block_raw]
    rows['information_16_to_rank_null']=np.r_[np.full(15,np.nan),block_null.mean(0)]
    rows['information_16_to_rank_excess']=rows.information_16_to_rank_raw-rows.information_16_to_rank_null
    block_null_sum=block_null[:,-1]
    record=dict(matrix_id=ident,target_umi=target,U=U,replicate=rep,n_gap=int(expected.n_gap),n_gap16_32=int(detected[15:].sum()),information_1_15_raw=early,information_1_32_raw=full,information_16_32_raw=block,information_16_32_null=float(block_null_sum.mean()),information_16_32_excess=float(block-block_null_sum.mean()),block_null_q025=float(np.quantile(block_null_sum,.025)),block_null_q975=float(np.quantile(block_null_sum,.975)),spectral_max_abs_error=err,orthogonality_error=orth,information_additivity_error=add_error,block_additivity_error=block_error)
    return record,rows

def run_rep(rep):
    rng=np.random.default_rng(SEED+10000*rep);current=COUNTS.copy();previous=1.;records=[];frames=[]
    for target in TARGETS[-2::-1]:
        fraction=target/881;current.data=rng.binomial(current.data,fraction/previous).astype(np.int32);current.eliminate_zeros();previous=fraction
        r,f=analyze(current,f'u{target:04d}_r{rep}',int(target),rep);records.append(r);frames.append(f)
    current=COUNTS.copy();seed400=20261105+10000*rep
    current.data=np.random.default_rng(seed400).binomial(current.data,400/881).astype(np.int32);current.eliminate_zeros()
    r,f=analyze(current,f'u0400_r{rep}',400,rep);records.append(r);frames.append(f)
    pd.DataFrame(records).to_csv(T/f'matrix_information_rep{rep}.csv',index=False)
    pd.concat(frames).to_csv(T/f'pc_information_rep{rep}.csv.gz',index=False)
    print(f'Replicate path{rep}:27 matrices reproduced and analyzed',flush=True)
    return records

def main():
    global COUNTS,REFERENCE,PERM,SPECTRA,CALLS
    start=time.time()
    with gzip.open(SOURCE,'rb') as f:COUNTS=mmread(f).T.tocsr().astype(np.int32)
    assert COUNTS.shape==(5868,2000) and np.median(np.asarray(COUNTS.sum(1)).ravel())==881
    REFERENCE=prior.q8(prior.norm(COUNTS),REFERENCE_SEED)
    assert np.max(np.abs(REFERENCE.T@REFERENCE-np.eye(8)))<1e-10
    rng=np.random.default_rng(PERMUTATION_SEED)
    PERM=np.concatenate([REFERENCE[rng.permutation(len(REFERENCE))] for _ in range(B)],axis=1)
    SPECTRA=pd.read_csv(GAP/'tables/spike_membership.csv.gz');SPECTRA=SPECTRA.loc[SPECTRA['rank'].le(32)].set_index('matrix_id')
    CALLS=pd.read_csv(GAP/'tables/spike_counts.csv').set_index('matrix_id')
    rfull,ffull=analyze(COUNTS,'original_full',881,1)
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('fork')) as pool:
        records=[r for batch in pool.map(run_rep,range(1,6)) for r in batch]
    records.append(rfull)
    matrix=pd.DataFrame(records).sort_values(['target_umi','replicate']);matrix.to_csv(T/'matrix_information.csv',index=False)
    frame=pd.concat([ffull]+[pd.read_csv(T/f'pc_information_rep{r}.csv.gz') for r in range(1,6)]).sort_values(['target_umi','replicate','rank'])
    frame.to_csv(T/'ordered_pc_information.csv.gz',index=False)
    assert len(matrix)==136 and len(frame)==136*32 and matrix.target_umi.nunique()==28
    assert set(matrix.matrix_id)==set(CALLS.index)
    assert (frame.information_raw>=0).all()
    assert np.max(np.abs(-.5*np.log1p(-frame.rho_conditional**2)-frame.information_raw))<1e-9
    facts=dict(all_numeric_checks_passed=True,n_cells=5868,n_hvg_genes=2000,reference_hvg_umi=881,reference_rank=8,n_matrices=len(matrix),n_depths=28,n_ranks=32,focus_ranks=list(range(16,33)),n_null_permutations=B,all_phase_spectra_reproduced=True,all_phase_calls_reproduced=True,max_spectral_error=float(matrix.spectral_max_abs_error.max()),max_information_additivity_error=float(matrix.information_additivity_error.max()),max_block_additivity_error=float(matrix.block_additivity_error.max()),all_block_prefixes_checked_by_logdet=True,information_not_threshold_gated=True,information_not_forced_monotone=True,shared_molecule_reference=True,endpoint_replicates=1,elapsed_seconds=time.time()-start)
    (W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
    sources=[SOURCE,PCA_PATH,INFO_PATH,NULL_PATH,GAP/'tables/spike_counts.csv',GAP/'tables/spike_membership.csv.gz']
    manifest=dict(sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],sampling='Exact5 nested full-count paths used by accepted phase sweep; seedbase20261029+10000*rep; same descending targets. Additional400-UMI seeds20261105+10000*rep. One original881 endpoint.',reference='Unscaled log1pCP10K rank8 PCA score basis of original881-UMI matrix; same5868 cells and2000HVGs, QR orthonormalized.',reference_pca_seed=REFERENCE_SEED,permutation_seed=PERMUTATION_SEED,permutations=B,information='Ordered Gaussian CCA conditional increments -0.5*log(1-rho_j^2), conditioned on all earlier standardized PCs. Focus accumulation sums increments16..k, equivalently I(PC1..k;R)-I(PC1..15;R).',null='Subtract each matrix/rank mean from100 row-permutations of reference. For cumulative blocks sum within each matrix before aggregating replicate spread. Null subtraction does not remove shared-molecule bias.',phase='Accepted smoothed gap cutoff and monotone rank frequencies retained. Rows are re-ranked eigenvalues, not matched original PC identities.',scope='45–881 full-count UMI design requested by user; no50% reference/query split.',limitation='Queries are thinnings of their full-depth reference; this measures shared-reference information recovery and can be optimistic. It is not independent-molecule validation or true total transcriptome information; target is rank8 RNA reference.')
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(facts,indent=2),flush=True)
    print(matrix.groupby('target_umi').agg(U=('U','mean'),info=('information_16_32_excess','mean'),sd=('information_16_32_excess','std')).to_string(),flush=True)

if __name__=='__main__':main()
