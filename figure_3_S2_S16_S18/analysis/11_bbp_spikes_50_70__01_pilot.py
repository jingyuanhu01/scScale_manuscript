#!/usr/bin/env python3
"""Describe full-original PC ranks 50--70 without equating rank with identity."""
from pathlib import Path
import gzip, hashlib, json, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import sparse,linalg
from scipy.io import mmread
from scipy.optimize import linear_sum_assignment

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_spikes_50_70_20261105'; T=W/'tables'
SRC=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs'
P=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
OLD=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
SOURCE=SRC/'05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
RANKS=np.arange(50,71); IDX=RANKS-1
COUNTS=ANCHOR=CURVE=None

def normalized(x):
    total=np.asarray(x.sum(1)).ravel().astype(float)
    scale=np.divide(1e4,total,out=np.zeros_like(total),where=total>0)
    z=(sparse.diags(scale)@x.astype(np.float32)).tocsr(); z.data=np.log1p(z.data)
    z=z.toarray().astype(float); z-=z.mean(0)
    sd=z.std(0,ddof=1); sd[sd<1e-12]=1; z/=sd
    return z

def pca(x):
    z=normalized(x)
    ev,v=linalg.eigh(z.T@z/len(z),subset_by_index=[2000-150,1999],driver='evr',check_finite=False)
    ev=ev[::-1]; v=v[:,::-1]
    signs=np.sign(v[np.abs(v).argmax(0),np.arange(v.shape[1])]); v*=signs
    return ev,v,z

def residualize(a,groups):
    a=np.asarray(a,float).copy()
    if a.ndim==1:a=a[:,None]
    for group in np.unique(groups): a[groups==group]-=a[groups==group].mean(0)
    return a

def unit(a):
    a=np.asarray(a,float); sd=np.sqrt((a*a).sum(0)); sd[sd<1e-12]=1
    return a/sd

def grouped_r2(y,groups):
    y=y-y.mean(0); remaining=residualize(y,groups)
    return 1-(remaining*remaining).sum(0)/(y*y).sum(0)

def stability(task):
    target,rep=task; start=time.time()
    # Target 400 exactly reproduces the already displayed five realizations.
    seed=20261105+10000*rep if target==400 else 20261105+100000*target+10000*rep
    current=COUNTS.copy()
    current.data=np.random.default_rng(seed).binomial(current.data,target/881).astype(np.int32)
    current.eliminate_zeros()
    U=float(np.median(np.asarray(current.sum(1)).ravel()))
    ev,v,z=pca(current)
    overlap=(ANCHOR.T@v)**2
    a,b=linear_sum_assignment(-overlap)
    matches=dict(zip(a,b))
    edge=float(np.interp(np.log(U),np.log(CURVE.U),CURVE.smooth_mp_edge))
    rows=[]
    for j,rank in enumerate(RANKS):
        k=matches[j]
        rows.append(dict(target_umi=target,U=U,replicate=rep,seed=seed,anchor_rank=int(rank),
            matched_rank=int(k+1),matched_loading_cos2=float(overlap[j,k]),
            same_rank_loading_cos2=float(overlap[j,rank-1]),
            rank40_80_projection=float(overlap[j,39:80].sum()),
            matched_eigenvalue=float(ev[k]),interpolated_edge=edge,matched_above_edge=bool(ev[k]>edge)))
    if target==400:
        previous=pd.read_csv(P/'clean_400/tables/spectra_400.csv.gz')
        observed=previous.loc[previous.matrix_id.eq(f'u0400_r{rep}')].eigenvalue.to_numpy()[:150]
        assert np.allclose(observed,ev,rtol=1e-9,atol=1e-10)
    print(f'stability {target} r{rep}, actual={U:g}, {time.time()-start:.1f}s',flush=True)
    return rows

def main():
    global COUNTS,ANCHOR,CURVE
    start=time.time()
    with gzip.open(SOURCE,'rb') as f: COUNTS=mmread(f).T.tocsr().astype(np.int32)
    assert COUNTS.shape==(5868,2000)
    genes=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_genes.csv.gz').gene.astype(str).to_numpy()
    meta=pd.read_csv(SRC/'03_testing_matrix/03_metadata.csv.gz')
    cells=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_cells.csv.gz')
    assert np.array_equal(cells.cell_id,meta.cell_id)
    donors=meta.Donor.astype(str).to_numpy()
    types=meta.Cell_type.astype(str).to_numpy()
    ev,v,z=pca(COUNTS); ANCHOR=v[:,IDX]
    reference=pd.read_csv(P/'tables/original_881_spectrum_with_calls.csv').eigenvalue.to_numpy()[:150]
    assert np.allclose(ev,reference,rtol=1e-9,atol=1e-10)
    scores=z@ANCHOR
    assert np.max(np.abs((scores.T@scores/len(scores))/np.sqrt(ev[IDX,None]*ev[None,IDX])-np.eye(21)))<1e-8
    pd.DataFrame(ANCHOR,index=genes,columns=[f'PC{rank}' for rank in RANKS]).to_csv(T/'original_881_loadings.csv.gz',index_label='gene')
    loading_rows=[]
    for j,rank in enumerate(RANKS):
        for direction,order in [('positive',np.argsort(-ANCHOR[:,j])[:15]),('negative',np.argsort(ANCHOR[:,j])[:15])]:
            for position,g in enumerate(order,1):
                loading_rows.append(dict(rank=int(rank),direction=direction,position=position,gene=genes[g],
                    loading=float(ANCHOR[g,j]),detection_fraction=float((COUNTS[:,g]>0).mean())))
    pd.DataFrame(loading_rows).to_csv(T/'top_gene_loadings.csv',index=False)

    # Exact spectral trajectories from the existing, full-original-count sweep.
    d=pd.read_csv(P/'edge_only/tables/spike_counts.csv')
    all_s=pd.concat([pd.read_csv(OLD/'tables/dense_spectra.csv.gz')[['matrix_id','rank','eigenvalue']],
        pd.read_csv(P/'clean_400/tables/spectra_400.csv.gz')],ignore_index=True)
    phase=all_s.loc[all_s['rank'].between(50,70)].merge(d[['matrix_id','target_umi','U','replicate','mp_edge']],on='matrix_id',validate='many_to_one')
    phase['ratio']=phase.eigenvalue/phase.mp_edge; phase['above_edge']=phase.ratio>1
    phase.to_csv(T/'rank_spectral_trajectories.csv.gz',index=False)
    ps=phase.groupby(['rank','target_umi']).agg(U=('U','mean'),n=('matrix_id','size'),
        ratio_mean=('ratio','mean'),ratio_sd=('ratio','std'),detected_fraction=('above_edge','mean')).reset_index()
    ps.to_csv(T/'rank_phase_summary.csv',index=False)
    crossings=[]
    for rank,g in ps.groupby('rank'):
        g=g.sort_values('U'); majority=g.detected_fraction.ge(.5).to_numpy(); unanimous=g.detected_fraction.eq(1).to_numpy()
        sustained=lambda a:next((float(g.iloc[i].U) for i in range(len(a)) if a[i:].all()),float('nan'))
        crossings.append(dict(rank=int(rank),sustained_majority_umi=sustained(majority),sustained_all_replicates_umi=sustained(unanimous),
            ratio_at_881=float(g.iloc[-1].ratio_mean)))
    crossing=pd.DataFrame(crossings); crossing.to_csv(T/'rank_crossings.csv',index=False)

    # Score biological programs on genes completely outside the PCA panel.
    allcounts=sparse.load_npz(SRC/'03_testing_matrix/03_counts_all_genes.npz').tocsr()
    gene_frame=pd.read_csv(SRC/'03_testing_matrix/03_genes.csv')
    allgenes=gene_frame['index'].astype(str).to_numpy(); lookup={g:i for i,g in enumerate(allgenes)}
    hidx=np.array([lookup[g] for g in genes]); assert (allcounts[:,hidx]!=COUNTS).nnz==0
    heldout=np.array([g not in set(genes) for g in allgenes])
    total=np.asarray(allcounts.sum(1)).ravel().astype(float)
    total_hvg=np.asarray(COUNTS.sum(1)).ravel().astype(float)
    other_total=total-total_hvg
    pathways=ROOT/'jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt'
    sets=[]
    for line in pathways.read_text().splitlines():
        fields=line.split('\t')
        idx=np.array([lookup[g] for g in dict.fromkeys(fields[2:]) if g in lookup and heldout[lookup[g]]],int)
        if len(idx)>=10: sets.append((fields[0],'Pathway',idx))
    markers=pd.read_csv(SRC/'19_marker_order/19_fixed_reference_marker_order.csv')
    for celltype in ['TN','TCM','TEM','TEMRA','nTreg']:
        top=markers.loc[markers.Cell_type.eq(celltype)].sort_values('rank').head(50)
        idx=np.array([lookup[g] for g in top.gene if g in lookup and heldout[lookup[g]]],int)
        if len(idx)>=3:sets.append((celltype+' markers','DEG marker set',idx))
    targets=[]; names=[]; families=[]; lengths=[]
    scale=np.divide(1e4,other_total,out=np.zeros_like(other_total),where=other_total>0)
    for name,family,idx in sets:
        zz=(sparse.diags(scale)@allcounts[:,idx].astype(np.float32)).toarray().astype(float)
        zz=np.log1p(zz); zz-=zz.mean(0); sd=zz.std(0); keep=sd>1e-8
        if keep.sum()<3:continue
        zz=zz[:,keep]/sd[keep]
        targets.append(zz.mean(1)); names.append(name); families.append(family); lengths.append(int(keep.sum()))
    Y=np.column_stack(targets)
    sd_scores=residualize(scores,donors); y_donor=residualize(Y,donors)
    corr=unit(sd_scores).T@unit(y_donor)
    strata=np.char.add(np.char.add(donors.astype(str),'|'),types.astype(str))
    within=unit(residualize(scores,strata)).T@unit(residualize(Y,strata))
    assoc=[]; donor_assoc=[]
    for j,rank in enumerate(RANKS):
        for k,name in enumerate(names):
            donor_r=[]
            for donor in np.unique(donors):
                take=donors==donor
                xx=scores[take,j]; yy=Y[take,k]
                value=float(np.corrcoef(xx,yy)[0,1]); donor_r.append(value)
                donor_assoc.append(dict(rank=int(rank),target=name,donor=donor,correlation=value))
            assoc.append(dict(rank=int(rank),target=name,family=families[k],n_heldout_genes=lengths[k],
                donor_centered_r=float(corr[j,k]),within_donor_type_r=float(within[j,k]),
                same_sign_donors=int(np.sum(np.sign(donor_r)==np.sign(corr[j,k]))),n_donors=len(donor_r),
                donor_min_r=min(donor_r),donor_max_r=max(donor_r)))
    ass=pd.DataFrame(assoc); ass.to_csv(T/'heldout_gene_program_associations.csv',index=False)
    pd.DataFrame(donor_assoc).to_csv(T/'program_correlations_by_donor.csv',index=False)
    mt=np.array([str(g).upper().startswith('MT-') for g in allgenes])
    mito=np.asarray(allcounts[:,mt].sum(1)).ravel()/total
    qc=np.column_stack([np.log1p(total),np.log1p(total_hvg),np.log1p(np.asarray((allcounts>0).sum(1)).ravel()),mito])
    qc_names=['log_total_RNA_UMI','log_HVG_UMI','log_detected_genes','mitochondrial_fraction']
    qc_corr=unit(sd_scores).T@unit(residualize(qc,donors))
    energy_corr=unit(residualize(scores*scores,donors)).T@unit(residualize(qc,donors))
    detection=np.asarray((COUNTS>0).mean(0)).ravel()
    pd.DataFrame([dict(rank=int(rank),metric=name,donor_centered_r=float(energy_corr[j,k])) for j,rank in enumerate(RANKS) for k,name in enumerate(qc_names)]).to_csv(T/'score_energy_technical_correlations.csv',index=False)
    pd.DataFrame([dict(rank=int(rank),metric=name,donor_centered_r=float(qc_corr[j,k])) for j,rank in enumerate(RANKS) for k,name in enumerate(qc_names)]).to_csv(T/'technical_correlations.csv',index=False)
    donor_r2=grouped_r2(scores,donors)
    type_design=residualize(pd.get_dummies(types).to_numpy(float),donors)
    predicted=type_design@np.linalg.lstsq(type_design,sd_scores,rcond=None)[0]
    celltype_r2=(predicted*predicted).sum(0)/(sd_scores*sd_scores).sum(0)
    # Positive controls verify that the held-out gene scores can detect the
    # strong biological axes, while remaining purely descriptive associations.
    control_ranks=np.array([1,2,3,4,5,8,10,20,30,40])
    cs=z@v[:,control_ranks-1]; csd=residualize(cs,donors)
    cc=unit(csd).T@unit(y_donor)
    cp=type_design@np.linalg.lstsq(type_design,csd,rcond=None)[0]
    cr2=(cp*cp).sum(0)/(csd*csd).sum(0)
    control_rows=[]
    for j,rank in enumerate(control_ranks):
        best=int(np.argmax(np.abs(cc[j])))
        weights=v[:,rank-1]**2
        control_rows.append(dict(rank=int(rank),strongest_heldout_program=names[best],program_r=float(cc[j,best]),
            celltype_r2_within_donor=float(cr2[j]),rare_gene_loading_mass=float(weights[detection<.01].sum())))
    pd.DataFrame(control_rows).to_csv(T/'positive_controls.csv',index=False)
    deciles=pd.qcut(total,10,labels=False,duplicates='drop')
    energy=scores*scores/np.mean(scores*scores,axis=0)
    energy_rows=[]
    for decile in np.unique(deciles):
        take=deciles==decile
        for j,rank in enumerate(RANKS):
            energy_rows.append(dict(rank=int(rank),total_umi_decile=int(decile)+1,n_cells=int(take.sum()),
                mean_total_umi=float(total[take].mean()),mean_normalized_score_energy=float(energy[take,j].mean())))
    pd.DataFrame(energy_rows).to_csv(T/'score_energy_by_depth_decile.csv',index=False)
    summary=[]
    for j,rank in enumerate(RANKS):
        a=ass.loc[ass['rank'].eq(rank)].copy(); a['magnitude']=a.donor_centered_r.abs(); best=a.sort_values('magnitude',ascending=False).iloc[0]
        order=np.argsort(-np.abs(ANCHOR[:,j])); sq=ANCHOR[:,j]**2
        qc_best=int(np.argmax(np.abs(qc_corr[j])))
        score_weights=scores[:,j]**2/(scores[:,j]**2).sum()
        summary.append(dict(rank=int(rank),eigenvalue=float(ev[rank-1]),top_genes=', '.join(genes[order[:6]]),
            effective_loading_genes=float(1/(sq*sq).sum()),top5_loading_mass=float(sq[order[:5]].sum()),
            effective_score_cells=float(1/(score_weights*score_weights).sum()),top10_cell_score_mass=float(np.sort(score_weights)[-10:].sum()),
            donor_r2=float(donor_r2[j]),celltype_r2_within_donor=float(celltype_r2[j]),
            strongest_heldout_program=best.target,program_r=float(best.donor_centered_r),within_type_program_r=float(best.within_donor_type_r),
            same_sign_donors=int(best.same_sign_donors),n_donors=int(best.n_donors),
            strongest_qc=qc_names[qc_best],qc_r=float(qc_corr[j,qc_best])))
        summary[-1]['score_energy_log_total_umi_r']=float(energy_corr[j,0])
        summary[-1]['rare_gene_loading_mass']=float(sq[detection<.01].sum())
        summary[-1]['loading_weighted_detection_fraction']=float(sq@detection)
    summary=pd.DataFrame(summary).merge(crossing,on='rank')
    summary.to_csv(T/'component_summary.csv',index=False)
    pd.crosstab(meta.Donor,pd.Series(types,name='cell_type')).to_csv(T/'cohort_composition.csv')
    print(summary[['rank','top_genes','strongest_heldout_program','program_r','donor_r2','celltype_r2_within_donor','sustained_majority_umi']].to_string(index=False),flush=True)

    CURVE=pd.read_csv(P/'tables/edge_curve.csv')
    tasks=[(u,rep) for u in [200,400,600,800] for rep in range(1,6)]
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('fork')) as pool:
        match_rows=[row for batch in pool.map(stability,tasks) for row in batch]
    matches=pd.DataFrame(match_rows); matches.to_csv(T/'loading_matches.csv',index=False)
    stability_summary=matches.groupby(['anchor_rank','target_umi']).agg(U=('U','mean'),
        matched_cos2_mean=('matched_loading_cos2','mean'),matched_cos2_sd=('matched_loading_cos2','std'),
        same_rank_cos2_mean=('same_rank_loading_cos2','mean'),neighborhood_projection_mean=('rank40_80_projection','mean'),
        matched_rank_min=('matched_rank','min'),matched_rank_max=('matched_rank','max')).reset_index()
    stability_summary.to_csv(T/'loading_stability_summary.csv',index=False)
    summary=summary.merge(stability_summary.loc[stability_summary.target_umi.eq(400),['anchor_rank','matched_cos2_mean','same_rank_cos2_mean','neighborhood_projection_mean','matched_rank_min','matched_rank_max']],left_on='rank',right_on='anchor_rank').drop(columns='anchor_rank')
    summary.to_csv(T/'component_summary.csv',index=False)
    sources=[SOURCE,SRC/'03_testing_matrix/03_counts_all_genes.npz',pathways]
    manifest=dict(n_cells=5868,n_hvgs=2000,anchor='original full 881-UMI standardized PCA',ranks=RANKS.tolist(),
        spike_definition='eigenvalue > smooth MP edge, no margin',biological_targets='Gene modules entirely outside the 2,000-HVG panel, normalized using non-HVG RNA; descriptive correlations, not independent-cell validation.',
        matching='One-to-one assignment maximizing squared loading cosine for 21 anchors against top 150 PCs. Also report same-rank cosine and projection into the fixed rank40--80 neighborhood.',
        matching_limitation='Anchor and thinnings share original counts. This is descriptive technical persistence, not independent-molecule information or proof of a phase transition.',
        phase_limitation='Rank-based crossings do not establish persistence of one biological mode; sampled-depth thresholds are descriptive, not asymptotic critical points.',
        sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],elapsed_seconds=time.time()-start)
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    facts=dict(all_numeric_checks_passed=True,full_eigenvalues_reproduced=True,target400_replicate_eigenvalues_reproduced=True,
        n_rank_phase_rows=len(phase),expected_rank_phase_rows=136*21,n_loading_match_rows=len(matches),
        n_donors=len(np.unique(donors)),cell_types=np.unique(types).tolist(),n_heldout_programs=len(names),
        all_targets_exclude_hvgs=True,no_multiple_testing_significance_claim=True)
    assert len(phase)==136*21 and len(matches)==20*21
    assert matches.matched_loading_cos2.between(0,1+1e-10).all()
    assert matches.rank40_80_projection.between(0,1+1e-10).all()
    (W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
    print(json.dumps(facts,indent=2),flush=True)

if __name__=='__main__':main()
