#!/usr/bin/env python3
from pathlib import Path
import gzip,json,hashlib,time,importlib.util
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.optimize import linear_sum_assignment
from enrichment import read_sets,run as run_enrichment

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_spikes_16_32_biology_20261105'; T=W/'tables'
SRC=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs'
SOURCE=SRC/'05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz'
P=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
GAP=ROOT/'jingyuan/tcell_gap_cutoff_20261105'
EMERGE=ROOT/'jingyuan/tcell_gap_emergence_20261105'
HALLMARK=ROOT/'jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt'
REACTOME=W/'reference/ReactomePathways.gmt'
UTILITY=ROOT/'jingyuan/tcell_spikes_50_70_20261105/code/01_pilot.py'
spec=importlib.util.spec_from_file_location('prior_pilot',UTILITY); utility=importlib.util.module_from_spec(spec); spec.loader.exec_module(utility)
pca=utility.pca; residualize=utility.residualize; unit=utility.unit
RANKS=np.arange(16,33); IDX=RANKS-1
COUNTS=ANCHOR=CURVE=EXACT=None

def stability(task):
    target,rep=task
    seed=20261105+10000*rep if target==400 else 20261105+100000*target+10000*rep
    current=COUNTS.copy(); current.data=np.random.default_rng(seed).binomial(current.data,target/881).astype(np.int32); current.eliminate_zeros()
    U=float(np.median(np.asarray(current.sum(1)).ravel()))
    ev,v,z=pca(current); overlap=(ANCHOR.T@v)**2
    a,b=linear_sum_assignment(-overlap); matches=dict(zip(a,b))
    cutoff=float(np.interp(np.log(U),np.log(CURVE.U),CURVE.cutoff))
    if target==400:
        cutoff=float(EXACT.loc[EXACT.matrix_id.eq(f'u0400_r{rep}'),'gap_cutoff'].iloc[0])
        previous=pd.read_csv(P/'clean_400/tables/spectra_400.csv.gz')
        observed=previous.loc[previous.matrix_id.eq(f'u0400_r{rep}')].eigenvalue.to_numpy()[:150]
        assert np.allclose(observed,ev,rtol=1e-9,atol=1e-10)
    rows=[]
    for j,rank in enumerate(RANKS):
        k=matches[j]
        rows.append(dict(target_umi=target,U=U,replicate=rep,seed=seed,anchor_rank=int(rank),matched_rank=int(k+1),
            matched_loading_cos2=float(overlap[j,k]),same_rank_loading_cos2=float(overlap[j,rank-1]),rank10_40_projection=float(overlap[j,9:40].sum()),
            matched_eigenvalue=float(ev[k]),gap_cutoff=cutoff,matched_above_gap_cutoff=bool(ev[k]>cutoff)))
    print(f'Loading stability {target} r{rep} complete',flush=True)
    return rows

def category_associations(scores,meta,donors):
    residual_scores=residualize(scores,donors); total=(residual_scores**2).sum(0)
    rows=[]; populations=[]
    for field in ['Cell_type','Cell_population','Activation_level','Time_point','Cell_culture_batch','Sample_id']:
        labels=meta[field].fillna('Missing').astype(str).to_numpy()
        design=residualize(pd.get_dummies(labels).to_numpy(float),donors)
        predicted=design@np.linalg.lstsq(design,residual_scores,rcond=None)[0]
        r2=(predicted**2).sum(0)/total
        for j,rank in enumerate(RANKS):rows.append(dict(rank=int(rank),annotation=field,within_donor_r2=float(r2[j]),n_levels=len(np.unique(labels))))
        if field=='Cell_population':
            sd=np.sqrt(np.mean(scores**2,axis=0))
            for group in np.unique(labels):
                take=labels==group; values=residual_scores[take]/sd
                for j,rank in enumerate(RANKS):populations.append(dict(rank=int(rank),population=group,n_cells=int(take.sum()),mean_standardized_score=float(values[:,j].mean())))
    pd.DataFrame(rows).to_csv(T/'annotation_associations.csv',index=False)
    pd.DataFrame(populations).to_csv(T/'population_score_summary.csv',index=False)
    return pd.DataFrame(rows)

def main():
    global COUNTS,ANCHOR,CURVE,EXACT
    start=time.time()
    with gzip.open(SOURCE,'rb') as handle:COUNTS=mmread(handle).T.tocsr().astype(np.int32)
    assert COUNTS.shape==(5868,2000)
    genes=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_genes.csv.gz').gene.astype(str).to_numpy()
    meta=pd.read_csv(SRC/'03_testing_matrix/03_metadata.csv.gz'); cells=pd.read_csv(SRC/'05_scscale_hvg_matrix/05_cells.csv.gz')
    assert np.array_equal(cells.cell_id,meta.cell_id)
    donors=meta.Donor.astype(str).to_numpy(); types=meta.Cell_type.astype(str).to_numpy()
    ev,v,z=pca(COUNTS); ANCHOR=v[:,IDX]; scores=z@ANCHOR
    original=pd.read_csv(P/'tables/original_881_spectrum_with_calls.csv').eigenvalue.to_numpy()[:150]
    assert np.allclose(ev,original,rtol=1e-9,atol=1e-10)
    detection=np.asarray((COUNTS>0).mean(0)).ravel()
    pd.DataFrame(ANCHOR,index=genes,columns=[f'PC{rank}' for rank in RANKS]).to_csv(T/'original_881_loadings.csv.gz',index_label='gene')
    print('FULL PCA REPRODUCED',flush=True)
    for j,rank in enumerate(RANKS):
        pos=np.argsort(-ANCHOR[:,j])[:6]; neg=np.argsort(ANCHOR[:,j])[:6]
        print(f'PC{rank}: positive '+', '.join(genes[pos])+'; negative '+', '.join(genes[neg]),flush=True)
    sets=read_sets(HALLMARK,REACTOME)
    enrich=run_enrichment(ANCHOR,genes,detection,RANKS,sets,T)

    allcounts=sparse.load_npz(SRC/'03_testing_matrix/03_counts_all_genes.npz').tocsr()
    allgenes=pd.read_csv(SRC/'03_testing_matrix/03_genes.csv')['index'].astype(str).to_numpy(); lookup={g:i for i,g in enumerate(allgenes)}
    hvg=set(genes); hidx=np.array([lookup[g] for g in genes]); assert (allcounts[:,hidx]!=COUNTS).nnz==0
    total=np.asarray(allcounts.sum(1)).ravel().astype(float); panel_total=np.asarray(COUNTS.sum(1)).ravel().astype(float); other_total=total-panel_total
    mt=np.array([g.upper().startswith('MT-') for g in allgenes]); mito=np.asarray(allcounts[:,mt].sum(1)).ravel()/total
    eligible_reactome=set(enrich.loc[enrich.top_n.eq(50)&enrich.collection.eq('Reactome')&enrich.q_hypergeom_global.le(.1),'pathway_id'])
    program_sets=[]
    for s in sets:
        if s['collection']=='Reactome' and s['pathway_id'] not in eligible_reactome:continue
        idx=np.array([lookup[g] for g in sorted(s['genes']) if g in lookup and g not in hvg],int)
        if 10<=len(idx)<=1000:program_sets.append((s['pathway'],s['collection'],s['pathway_id'],idx))
    markers=pd.read_csv(SRC/'19_marker_order/19_fixed_reference_marker_order.csv')
    for label in ['TN','TCM','TEM','TEMRA','nTreg']:
        top=markers.loc[markers.Cell_type.eq(label)].sort_values('rank').head(50)
        idx=np.array([lookup[g] for g in top.gene if g in lookup and g not in hvg],int)
        if len(idx)>=3:program_sets.append((label+' markers','Marker',label,idx))
    names=[]; families=[]; ids=[]; lengths=[]; values=[]; members=[]
    scale=np.divide(1e4,other_total,out=np.zeros_like(total),where=other_total>0)
    for name,family,identifier,idx in program_sets:
        expression=(sparse.diags(scale)@allcounts[:,idx].astype(np.float32)).toarray().astype(float)
        expression=np.log1p(expression); expression-=expression.mean(0); sd=expression.std(0); keep=sd>1e-8
        if keep.sum()<3:continue
        values.append((expression[:,keep]/sd[keep]).mean(1)); names.append(name); families.append(family); ids.append(identifier); lengths.append(int(keep.sum()))
        members.append(dict(target=name,collection=family,pathway_id=identifier,n_heldout_genes=int(keep.sum()),genes=';'.join(allgenes[idx[keep]])))
    pd.DataFrame(members).to_csv(T/'heldout_program_gene_sets.csv',index=False)
    Y=np.column_stack(values); sd_scores=residualize(scores,donors); y_donor=residualize(Y,donors)
    correlations=unit(sd_scores).T@unit(y_donor)
    strata=np.char.add(np.char.add(donors.astype(str),'|'),types.astype(str))
    within=unit(residualize(scores,strata)).T@unit(residualize(Y,strata))
    nuisance=np.column_stack([pd.get_dummies(donors).to_numpy(float),np.log1p(total),mito])
    score_qc=scores-nuisance@np.linalg.lstsq(nuisance,scores,rcond=None)[0]
    program_qc=Y-nuisance@np.linalg.lstsq(nuisance,Y,rcond=None)[0]
    adjusted=unit(score_qc).T@unit(program_qc)
    associations=[]; donor_rows=[]
    for j,rank in enumerate(RANKS):
        for k,name in enumerate(names):
            rs=[]
            for donor in np.unique(donors):
                take=donors==donor; value=float(np.corrcoef(scores[take,j],Y[take,k])[0,1]); rs.append(value)
                donor_rows.append(dict(rank=int(rank),target=name,collection=families[k],pathway_id=ids[k],donor=donor,r=value))
            associations.append(dict(rank=int(rank),target=name,collection=families[k],pathway_id=ids[k],n_heldout_genes=lengths[k],
                donor_centered_r=float(correlations[j,k]),within_donor_type_r=float(within[j,k]),donor_depth_mito_adjusted_r=float(adjusted[j,k]),
                same_sign_donors=int(np.sum(np.sign(rs)==np.sign(correlations[j,k]))),n_donors=len(rs),donor_min_r=min(rs),donor_max_r=max(rs)))
    A=pd.DataFrame(associations); A.to_csv(T/'heldout_gene_program_associations.csv',index=False)
    pd.DataFrame(donor_rows).to_csv(T/'program_correlations_by_donor.csv',index=False)
    annotation=category_associations(scores,meta,donors)
    qc=np.column_stack([np.log1p(total),np.log1p(panel_total),np.log1p(np.asarray((allcounts>0).sum(1)).ravel()),mito]); qc_names=['log_total_RNA_UMI','log_HVG_UMI','log_detected_genes','mitochondrial_fraction']
    qc_corr=unit(sd_scores).T@unit(residualize(qc,donors)); energy_corr=unit(residualize(scores*scores,donors)).T@unit(residualize(qc,donors))
    technical=[dict(rank=int(rank),metric=name,signed_score_r=float(qc_corr[j,k]),squared_score_r=float(energy_corr[j,k])) for j,rank in enumerate(RANKS) for k,name in enumerate(qc_names)]
    pd.DataFrame(technical).to_csv(T/'technical_correlations.csv',index=False)
    donor_r2=utility.grouped_r2(scores,donors)
    control_ranks=np.array([1,2,3,4,5,8]); control_scores=z@v[:,control_ranks-1]; control_r=unit(residualize(control_scores,donors)).T@unit(y_donor)
    controls=[]
    hallmark_idx=np.flatnonzero(np.array(families)=='Hallmark')
    for j,rank in enumerate(control_ranks):
        k=hallmark_idx[np.argmax(np.abs(control_r[j,hallmark_idx]))]
        controls.append(dict(rank=int(rank),strongest_hallmark=names[k],donor_centered_r=float(control_r[j,k])))
    pd.DataFrame(controls).to_csv(T/'positive_controls.csv',index=False)
    summary=[]
    for j,rank in enumerate(RANKS):
        sq=ANCHOR[:,j]**2; order=np.argsort(-sq); pos=np.argsort(-ANCHOR[:,j]); neg=np.argsort(ANCHOR[:,j])
        assoc=A.loc[A['rank'].eq(rank)]; best=assoc.iloc[np.argmax(assoc.donor_centered_r.abs().to_numpy())]
        hit=enrich.loc[enrich['rank'].eq(rank)&enrich.top_n.eq(50)].sort_values('q_detection_matched_global').iloc[0]
        def factor(field):return float(annotation.loc[annotation['rank'].eq(rank)&annotation.annotation.eq(field),'within_donor_r2'].iloc[0])
        summary.append(dict(rank=int(rank),eigenvalue=float(ev[rank-1]),top_positive_genes=', '.join(genes[pos[:6]]),top_negative_genes=', '.join(genes[neg[:6]]),
            effective_loading_genes=float(1/np.sum(sq*sq)),top5_loading_mass=float(sq[order[:5]].sum()),rare_gene_loading_mass=float(sq[detection<.01].sum()),
            loading_weighted_detection=float(sq@detection),donor_r2=float(donor_r2[j]),celltype_r2=factor('Cell_type'),population_r2=factor('Cell_population'),activation_r2=factor('Activation_level'),time_r2=factor('Time_point'),
            best_heldout_target=best.target,best_heldout_r=float(best.donor_centered_r),best_heldout_qc_adjusted_r=float(best.donor_depth_mito_adjusted_r),best_target_same_sign_donors=int(best.same_sign_donors),
            strongest_enrichment=hit.pathway,strongest_enrichment_direction=hit.direction,strongest_enrichment_overlap=hit.overlap,strongest_enrichment_q=float(hit.q_detection_matched_global),
            supported_pathway_hits=int(enrich.loc[enrich['rank'].eq(rank),'supported_both_nulls'].sum()),score_energy_log_umi_r=float(energy_corr[j,0])))
    summary=pd.DataFrame(summary).merge(pd.read_csv(EMERGE/'tables/rank_crossings.csv')[['rank','fitted_umi_50','first_sampled_umi_50']],on='rank')
    summary.to_csv(T/'component_summary.csv',index=False)
    print('BIOLOGICAL SUMMARY',flush=True)
    print(summary[['rank','top_positive_genes','top_negative_genes','supported_pathway_hits','best_heldout_target','best_heldout_r','population_r2']].to_string(index=False),flush=True)

    CURVE=pd.read_csv(GAP/'tables/cutoff_curves.csv',dtype={'rule':str}); CURVE=CURVE.loc[CURVE.rule.eq('99')]
    EXACT=pd.read_csv(GAP/'tables/spike_counts.csv')
    tasks=[(target,rep) for target in [100,200,400,600,800] for rep in range(1,6)]
    with ProcessPoolExecutor(max_workers=5,mp_context=mp.get_context('fork')) as pool:
        matches=pd.DataFrame([row for batch in pool.map(stability,tasks) for row in batch])
    matches.to_csv(T/'loading_matches.csv',index=False)
    stable=matches.groupby(['anchor_rank','target_umi']).agg(U=('U','mean'),matched_cos2_mean=('matched_loading_cos2','mean'),matched_cos2_sd=('matched_loading_cos2','std'),
        same_rank_cos2_mean=('same_rank_loading_cos2','mean'),local_subspace_mean=('rank10_40_projection','mean'),matched_detected_fraction=('matched_above_gap_cutoff','mean'),matched_rank_min=('matched_rank','min'),matched_rank_max=('matched_rank','max')).reset_index()
    stable.to_csv(T/'loading_stability_summary.csv',index=False)
    for target in [400,800]:
        keep=stable.loc[stable.target_umi.eq(target),['anchor_rank','matched_cos2_mean','same_rank_cos2_mean','matched_detected_fraction']].rename(columns={c:f'{c}_{target}' for c in ['matched_cos2_mean','same_rank_cos2_mean','matched_detected_fraction']})
        summary=summary.merge(keep,left_on='rank',right_on='anchor_rank').drop(columns='anchor_rank')
    summary.to_csv(T/'component_summary.csv',index=False)
    assert len(matches)==25*17 and matches.matched_loading_cos2.between(0,1+1e-10).all()
    assert matches.rank10_40_projection.between(0,1+1e-10).all()
    assert all(not(set(m['genes'].split(';'))&hvg) for m in members)
    facts=dict(all_numeric_checks_passed=True,n_cells=5868,n_hvg_genes=2000,n_pcs=17,n_loading_match_rows=len(matches),n_heldout_programs=len(names),
        n_pathways_tested=int(len(enrich)/(17*2*3)),n_supported_hits=int(enrich.supported_both_nulls.sum()),full_eigenvalues_reproduced=True,target400_spectra_reproduced=True,
        all_module_genes_outside_hvg_panel=True,shared_count_stability=True,no_independent_cell_validation=True,elapsed_seconds=time.time()-start)
    (W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
    sources=[SOURCE,SRC/'03_testing_matrix/03_counts_all_genes.npz',HALLMARK,REACTOME,UTILITY,GAP/'tables/cutoff_curves.csv',EMERGE/'tables/rank_crossings.csv']
    manifest=dict(anchor='Original 881-UMI PCA on frozen 2000 HVGs',pc_sign='Largest absolute gene loading is oriented positive; signs are arbitrary.',
        enrichment='Signed top-50 genes primary, top25/top100 sensitivity; 2000-HVG background; Hallmark and Reactome sets with 5–500 panel genes. Hypergeometric and exact detection-stratified hypergeometric-convolution nulls; BH jointly over all 17 PCs, both signs and both libraries, separately per list size and null.',
        heldout_programs='All eligible Hallmark sets and five marker sets; Reactome sets selected by top50 standard global q<=0.1. Genes outside HVGs only, normalized by non-HVG RNA. Correlations descriptive; same source cells.',
        stability='Five thinnings at 100,200,400,600,800, one-to-one loading-overlap matching against top150 PCs; reference shares original molecules. Projection to ranks10–40 is a multidimensional diagnostic.',
        rank_caveat='Monotone emergence depths refer to re-ranked spectra, not matched-anchor birth depths.',
        sources=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sources])
    (W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(facts,indent=2),flush=True)

if __name__=='__main__':main()
