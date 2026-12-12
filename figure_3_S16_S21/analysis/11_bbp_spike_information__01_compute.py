#!/usr/bin/env python3
"""Dense, molecule-disjoint T-cell PC information trajectories."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import importlib.util, gzip, json, hashlib, time
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy import linalg

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_spike_information_20261029'
OLD=ROOT/'jingyuan/tcell_rmt_phase_20261028'
SOURCE=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
spec=importlib.util.spec_from_file_location('prior',OLD/'code/01_compute.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
RATES=np.unique(np.r_[np.geomspace(.1,1,25),.2])
SEED=20261029;B=100;K=128
POOL=QR=PERM=None

def null_increments(c):
    g=np.broadcast_to(np.eye(8),(len(c),8,8)).copy();out=np.empty((len(c),c.shape[1]))
    for j in range(c.shape[1]):
        v=c[:,j,:];solution=np.linalg.solve(g,v[:,:,None])[:,:,0]
        r2=np.einsum('bi,bi->b',v,solution)
        assert np.max(r2)<1 and np.min(r2)>-1e-12
        out[:,j]=-.5*np.log1p(-np.clip(r2,0,1-1e-12))
        g-=v[:,:,None]*v[:,None,:]
    return out

def analyze(current,rep,idx):
    start=time.time();rate=float(RATES[idx]);ident='full_query' if rate==1 else f'q{idx:02d}_r{rep}'
    seed=20390820 if rate==1 else SEED+rep*10000+idx*100
    total=np.asarray(current.sum(1)).ravel();x=prior.norm(current)
    query8=prior.q8(x,seed)
    global_raw,rho=prior.mi(query8.T@QR)
    cnull=(query8.T@PERM).reshape(8,B,8).transpose(1,0,2)
    sv=np.linalg.svd(cnull,compute_uv=False)
    global_null=-.5*np.log1p(-np.clip(sv*sv,0,1-1e-12)).sum(1)
    x=x.astype(float);x-=x.mean(0);sd=x.std(0,ddof=1);sd[sd<1e-12]=1;x/=sd
    ev,vec=linalg.eigh(x.T@x/len(x),check_finite=False,driver='evd')
    ev=ev[::-1];vec=vec[:,::-1];keep=ev>max(ev[0],1)*len(ev)*np.finfo(float).eps
    ev=ev[keep];vec=vec[:,keep];assert len(ev)>=K
    scores=(x@vec[:,:K])/np.sqrt(len(x)*ev[:K])[None,:]
    orth_error=np.max(np.abs(scores.T@scores-np.eye(K)))
    assert orth_error<1e-8
    cross=scores.T@QR;inc=prior.increments(cross)
    cn=(scores.T@PERM).reshape(K,B,8).transpose(1,0,2)
    null=null_increments(cn)
    joint128,_=prior.mi(cross)
    add_error=abs(inc[:,1].sum()-joint128);assert add_error<1e-8
    rows=pd.DataFrame({'matrix_id':ident,'rank':np.arange(1,K+1),'eigenvalue':ev[:K],
        'rho_conditional':inc[:,0],'information_raw':inc[:,1],
        'information_null':null.mean(0),'null_q025':np.quantile(null,.025,axis=0),
        'null_q95':np.quantile(null,.95,axis=0),'null_q975':np.quantile(null,.975,axis=0),
        'information_excess':inc[:,1]-null.mean(0),'rho_marginal':np.linalg.norm(cross,axis=1)})
    record=dict(matrix_id=ident,fraction=rate,level_index=idx,replicate=rep,U=float(np.median(total)),
        n=len(x),p_original=2000,p_positive=len(ev),global_raw=global_raw,global_null=float(global_null.mean()),
        I_global=max(0,global_raw-global_null.mean()),information_top128=joint128,
        max_additivity_error=add_error,orthogonality_error=float(orth_error),tail_eigenvalue_bound=float(ev[K-1]),seed=seed)
    print(f'{ident} U={record["U"]:g} I_global={record["I_global"]:.4f} ({time.time()-start:.1f}s)',flush=True)
    return record,rows

def run_rep(rep):
    rng=np.random.default_rng(SEED+rep*10000);current=POOL.copy();prev=1.;records=[];frames=[]
    if rep==1:
        r,f=analyze(current,rep,len(RATES)-1);records.append(r);frames.append(f)
    for idx in range(len(RATES)-2,-1,-1):
        rate=float(RATES[idx]);current.data=rng.binomial(current.data,rate/prev).astype(np.int32)
        current.eliminate_zeros();prev=rate
        r,f=analyze(current,rep,idx);records.append(r);frames.append(f)
    pd.DataFrame(records).to_csv(W/'tables'/f'manifest_rep{rep}.csv',index=False)
    pd.concat(frames).to_csv(W/'tables'/f'information_rep{rep}.csv.gz',index=False)
    return records

if __name__=='__main__':
    start=time.time()
    # Preserve the original CSC storage order for the exact reference molecule split.
    with gzip.open(SOURCE,'rb') as f:counts=mmread(f).tocsr().T.astype(np.int32)
    reference=prior.thin(counts,.5,20260819);POOL=(counts-reference).tocsr();POOL.eliminate_zeros()
    assert counts.shape==(5868,2000) and (reference+POOL!=counts).nnz==0
    assert np.median(np.asarray(POOL.sum(1)).ravel())==441
    QR=prior.q8(prior.norm(reference),20260819)
    rng=np.random.default_rng(SEED+900000)
    PERM=np.concatenate([QR[rng.permutation(len(QR))] for _ in range(B)],axis=1)
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('fork')) as executor:
        records=[r for batch in executor.map(run_rep,range(1,6)) for r in batch]
    m=pd.DataFrame(records).sort_values(['fraction','replicate']);m.to_csv(W/'tables/matrix_manifest.csv',index=False)
    z=pd.concat([pd.read_csv(W/'tables'/f'information_rep{rep}.csv.gz') for rep in range(1,6)])
    z.to_csv(W/'tables/ordered_pc_information.csv.gz',index=False)
    previous=pd.read_csv(OLD/'tables/ordered_pc_information.csv.gz')
    previous=previous.loc[previous.matrix_id.eq('f1.0000_r1')&previous.spike_rank.le(K)].sort_values('spike_rank')
    current=z.loc[z.matrix_id.eq('full_query')].sort_values('rank')
    maxerr=float(np.max(np.abs(previous.information_raw.to_numpy()-current.information_raw.to_numpy())))
    assert maxerr<1e-8
    oldglobal=pd.read_csv(OLD/'tables/global_information.csv').set_index('matrix_id').loc['f1.0000_r1']
    full=m.set_index('matrix_id').loc['full_query'];assert abs(full.global_raw-oldglobal.I_raw)<1e-8
    manifest={'source':str(SOURCE),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'n_cells':5868,'n_hvgs':2000,'fractions':RATES.tolist(),'n_depths':len(RATES),'n_matrices':len(m),'thinning_replicates':5,'full_query_unique':True,'reference_split_seed':20260819,'new_thinning_seed_base':SEED,'permutation_seed':SEED+900000,'null_permutations':B,'n_pc_ranks':K,'global_rank':8,'max_full_query_information_difference_from_prior':maxerr,'full_query_global_raw_difference':float(full.global_raw-oldglobal.I_raw),'reference':'Fixed molecule-disjoint 50% reference, exact existing split; same cells, no independent-cell holdout.','scope':'45--441 observed HVG UMI range; 881 original matrix omitted because it includes reference molecules.','metric':'Ordered Gaussian conditional information increments in eigenvalue order, against rank-8 unscaled RNA reference.','global_metric':'Null-corrected Gaussian subspace information between unscaled rank-8 query and fixed reference scores.','elapsed_seconds':time.time()-start}
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)
