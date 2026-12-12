#!/usr/bin/env python3
"""Current manuscript cohort; RMT spectra and ordered spike/RNA information."""
import gzip, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, linalg
from scipy.io import mmread
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
WORK=ROOT/'jingyuan/tcell_rmt_phase_20261028'
SRC=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs'
SEED=20260819
OLD_RATES=[.05,.075,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,1.]
RATES=[.01,.02]+OLD_RATES
N_NULL=20
T=WORK/'tables'; INT=WORK/'intermediate'

def thin(x,p,seed):
    y=x.copy()
    if p<1:
        y.data=np.random.default_rng(seed).binomial(y.data,p).astype(np.int32)
        y.eliminate_zeros()
    return y

def norm(x,dense=True):
    totals=np.asarray(x.sum(1)).ravel().astype(float)
    scale=np.divide(10000.,totals,out=np.zeros_like(totals),where=totals>0)
    y=(sparse.diags(scale)@x.astype(np.float32)).tocsr()
    y.data=np.log1p(y.data)
    return y.toarray() if dense else y

def q8(x,seed):
    scores=PCA(n_components=8,svd_solver='randomized',random_state=seed).fit_transform(x)
    scores-=scores.mean(0)
    return np.linalg.qr(scores.astype(float))[0]

def mi(c):
    rho=np.linalg.svd(c,compute_uv=False)
    return float(-.5*np.log1p(-np.clip(rho*rho,0,1-1e-12)).sum()),rho

def increments(c):
    # Matrix determinant lemma: conditional CCA of this PC after earlier PCs.
    g=np.eye(c.shape[1]); out=[]
    for v in c:
        r2=float(v@np.linalg.solve(g,v))
        if r2>1+1e-7: raise ValueError(f'invalid conditional correlation {r2}')
        r2=np.clip(r2,0,1-1e-12)
        out.append((np.sqrt(r2),-.5*np.log1p(-r2)))
        g-=np.outer(v,v)
    return np.array(out)

def center_donor(a,donors):
    a=np.asarray(a,float).copy()
    if a.ndim==1:a=a[:,None]
    for d in np.unique(donors):a[donors==d]-=a[donors==d].mean(0)
    sd=np.sqrt((a*a).sum(0)); sd[sd<1e-12]=1
    return a/sd

def biology(full_counts,reference_hvg,query_x,evals,vec,hvg_names,metadata):
    allcounts=sparse.load_npz(SRC/'03_testing_matrix/03_counts_all_genes.npz').tocsr()
    allmeta=pd.read_csv(SRC/'03_testing_matrix/03_metadata.csv.gz')
    allgenes=pd.read_csv(SRC/'03_testing_matrix/03_genes.csv')['index'].astype(str)
    assert np.array_equal(allmeta.cell_id,metadata.cell_id)
    lookup={g:i for i,g in enumerate(allgenes)}
    hidx=np.array([lookup[g] for g in hvg_names])
    assert (allcounts[:,hidx]!=full_counts).nnz==0
    # Keep the exact manuscript molecular split on HVGs; split other genes independently.
    ref=thin(allcounts,.5,SEED+98765).tolil()
    ref[:,hidx]=reference_hvg
    ref=ref.tocsr()
    assert ref.min()>=0 and (allcounts-ref).min()>=0
    logref=norm(ref,dense=False)
    donors=metadata.Donor.astype(str).to_numpy()
    scores=query_x@vec[:,:300]
    # Orient full-depth PCs consistently by the largest absolute loading.
    signs=np.sign(vec[np.abs(vec).argmax(0),np.arange(vec.shape[1])])
    scores*=signs[:300]
    s=center_donor(scores,donors)
    labels=[]
    for value in metadata.Cell_population.astype(str):
        labels.append(next((t for t in ['TEMRA','TEM','TCM','TN','nTreg'] if value.startswith(t)),'Other'))
    labels=np.array(labels)
    # Reference clusters are frozen on independent reference molecules.
    xr=norm(reference_hvg).astype(float);xr-=xr.mean(0)
    sd=xr.std(0,ddof=1);sd[sd<1e-12]=1;xr/=sd
    rs=PCA(n_components=8,svd_solver='randomized',random_state=SEED).fit_transform(xr)
    cl=KMeans(n_clusters=5,n_init=20,random_state=SEED).fit_predict(rs)
    pd.crosstab(pd.Series(cl,name='reference_cluster'),pd.Series(labels,name='cell_type')).to_csv(T/'reference_cluster_composition.csv')
    targets=[];groups=[];names=[];ngenes=[]
    for i in range(5):targets.append((cl==i).astype(float));groups.append('Clustering');names.append(f'Cluster {i+1}');ngenes.append(0)
    markers=pd.read_csv(SRC/'19_marker_order/19_fixed_reference_marker_order.csv')
    markrows=[]
    for label in ['TN','TCM','TEM','TEMRA','nTreg']:
        rows=markers.loc[markers.Cell_type.eq(label)].sort_values('rank').head(20)
        idx=[lookup[g] for g in rows.gene if g in lookup]
        z=logref[:,idx].toarray().astype(float);z-=z.mean(0);sd=z.std(0);sd[sd<1e-12]=1;z/=sd
        targets.append(z.mean(1));groups.append('DEG markers');names.append(label+' markers');ngenes.append(len(idx))
        corr=s.T@center_donor(z,donors)
        for j,g in enumerate(rows.gene):
            for k in range(scores.shape[1]):markrows.append({'spike_rank':k+1,'cell_type':label,'gene':g,'correlation':corr[k,j]})
    pd.DataFrame(markrows).to_csv(T/'marker_gene_correlations.csv.gz',index=False)
    pathways=ROOT/'jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt'
    for line in pathways.read_text().splitlines():
        fields=line.split('\t');genes=[g for g in fields[2:] if g in lookup]
        idx=[lookup[g] for g in genes]
        z=logref[:,idx].toarray().astype(float);z-=z.mean(0);sd=z.std(0);keep=sd>1e-8
        z=z[:,keep]/sd[keep]
        if z.shape[1]<10:continue
        targets.append(z.mean(1));groups.append('Pathway');names.append(fields[0]);ngenes.append(z.shape[1])
    y=np.column_stack(targets)
    correlations=s.T@center_donor(y,donors)
    rows=[]
    for j,name in enumerate(names):
        for k in range(scores.shape[1]):rows.append({'spike_rank':k+1,'target':name,'family':groups[j],'n_genes':ngenes[j],'correlation':correlations[k,j]})
    pd.DataFrame(rows).to_csv(T/'biological_associations.csv.gz',index=False)
    rows=[]
    for k in [1,2,3,4,5,8,12,16,24,32,48,64,96,128]:
        qcl=KMeans(n_clusters=5,n_init=10,random_state=SEED).fit_predict(scores[:,:k])
        rows.append({'n_leading_pcs':k,'ARI_reference_clusters':adjusted_rand_score(cl,qcl),'ARI_cell_types':adjusted_rand_score(labels,qcl)})
    pd.DataFrame(rows).to_csv(T/'clustering_cumulative_spikes.csv',index=False)
    np.savez_compressed(INT/'full_query_biology.npz',scores=scores,targets=y,donors=donors,reference_clusters=cl,cell_types=labels)
    # Gene loadings permit inspection without equating association with causation.
    pd.DataFrame(vec[:,:300]*signs[:300],index=hvg_names,columns=[f'PC{k+1}' for k in range(300)]).to_csv(T/'full_query_gene_loadings.csv.gz',index_label='gene')

def main():
    start=time.time()
    matrix=SRC/'05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
    with gzip.open(matrix,'rb') as f:counts=mmread(f).tocsr().T.astype(np.int32)
    assert counts.shape==(5868,2000)
    cells=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_cells.csv.gz')
    metadata=pd.read_csv(SRC/'03_testing_matrix/03_metadata.csv.gz')
    assert np.array_equal(cells.cell_id,metadata.cell_id)
    genes=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_genes.csv.gz').gene.astype(str).to_numpy()
    reference=thin(counts,.5,SEED);pool=(counts-reference).tocsr();pool.eliminate_zeros()
    assert (reference+pool!=counts).nnz==0
    qr=q8(norm(reference),SEED)
    records=[];global_rows=[];inc_rows=[];canonical=[]
    for rate in RATES:
        ridx=OLD_RATES.index(rate) if rate in OLD_RATES else 20+RATES.index(rate)
        for rep in ([1] if rate==1 else [1,2,3]):
            seed=SEED+10000*ridx+rep
            query=thin(pool,rate,seed)
            x=norm(query)
            q=q8(x,seed);iraw,rho=mi(q.T@qr)
            rng=np.random.default_rng(seed+500000)
            null=[mi(q[rng.permutation(len(q))].T@qr)[0] for _ in range(N_NULL)]
            u=float(np.median(np.asarray(query.sum(1)).ravel()))
            ident=f'f{rate:.4f}_r{rep}'
            global_rows.append(dict(matrix_id=ident,fraction=rate,replicate=rep,median_hvg_umi=u,I_raw=iraw,I_null=np.mean(null),I_global=max(iraw-np.mean(null),0)))
            for k,r in enumerate(rho):canonical.append(dict(matrix_id=ident,component=k+1,rho=r,information=-.5*np.log1p(-r*r)))
            x=x.astype(float);x-=x.mean(0)
            sd=x.std(0,ddof=1);sd[sd<1e-12]=1;x/=sd
            covariance=x.T@x/len(x)
            vals,vec=linalg.eigh(covariance,check_finite=False,driver='evd');vals=vals[::-1];vec=vec[:,::-1]
            keep=vals>max(vals[0],1)*len(vals)*np.finfo(float).eps
            vals=vals[keep];vec=vec[:,keep]
            pd.DataFrame({'rank':np.arange(1,len(vals)+1),'eigenvalue':vals}).to_csv(INT/(ident+'_spectrum.csv'),index=False)
            records.append(dict(matrix_id=ident,fraction=rate,replicate=rep,median_hvg_umi=u,n=len(x),p_original=2000,p_positive=len(vals),zero_umi_cells=int((np.asarray(query.sum(1)).ravel()==0).sum())))
            # All PC directions represented, without storing large score matrices.
            cross=(vec.T@(x.T@qr))/np.sqrt(len(x)*vals)[:,None]
            inc=increments(cross)
            null_inc=[]
            rng=np.random.default_rng(seed+700000)
            for b in range(N_NULL):
                cn=(vec.T@(x.T@qr[rng.permutation(len(qr))]))/np.sqrt(len(x)*vals)[:,None]
                null_inc.append(increments(cn)[:,1])
            nb=np.mean(null_inc,axis=0)
            for k,(r,info) in enumerate(inc):inc_rows.append(dict(matrix_id=ident,spike_rank=k+1,rho_conditional=r,information_raw=info,information_null=nb[k],information_corrected=info-nb[k],rho_marginal=float(np.linalg.norm(cross[k]))))
            # Exact additivity check at several prefixes, before fitting spike membership.
            for k in [8,32,128,min(300,len(vals))]:
                assert np.isclose(inc[:k,1].sum(),mi(cross[:k])[0],atol=1e-8)
            if rate==1:biology(counts,reference,x,vals,vec,genes,metadata)
            print(f'{ident} U={u:g} global_MI={iraw-np.mean(null):.4f} positive={len(vals)} elapsed={time.time()-start:.1f}s',flush=True)
            pd.DataFrame(records).to_csv(T/'matrix_manifest.csv',index=False)
    pd.DataFrame(global_rows).to_csv(T/'global_information.csv',index=False)
    pd.DataFrame(canonical).to_csv(T/'rank8_canonical_modes.csv',index=False)
    pd.DataFrame(inc_rows).to_csv(T/'ordered_pc_information.csv.gz',index=False)
    sources=[matrix,SRC/'03_testing_matrix/03_counts_all_genes.npz',SRC/'19_marker_order/19_fixed_reference_marker_order.csv',ROOT/'jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt']
    manifest=dict(n_cells=5868,n_hvgs=2000,seed=SEED,fractions=RATES,replicates=3,full_depth_unique_draw=True,n_null=N_NULL,global_rank=8,split='exact existing HVG 50/50 molecular split',rmt_preprocessing='log1p CP10K; sample-SD feature standardization; covariance divisor n',global_preprocessing='existing unscaled log1p CP10K randomized rank-8 PCA',information='Gaussian subspace information; ordered conditional increments are order-dependent; no cell holdout',sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],elapsed_seconds=time.time()-start)
    (WORK/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('COMPUTE COMPLETE',flush=True)

if __name__=='__main__':main()
