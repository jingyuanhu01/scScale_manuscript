#!/usr/bin/env python3
"""Extend frozen-panel loading enrichment to PCs1–32 and merge loading tails."""
from pathlib import Path
import sys, gzip, json, hashlib, importlib.util, time
import numpy as np
import pandas as pd
from scipy.io import mmread
from scipy.stats import false_discovery_control

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_all32_heatmaps_20261105'; T=W/'tables'
OLD=ROOT/'jingyuan/tcell_spikes_16_32_biology_20261105'
sys.path.insert(0,str(OLD/'code'))
from enrichment import read_sets, run, bh
UTILITY=ROOT/'jingyuan/tcell_spikes_50_70_20261105/code/01_pilot.py'
spec=importlib.util.spec_from_file_location('pca_utility',UTILITY)
utility=importlib.util.module_from_spec(spec);spec.loader.exec_module(utility)
SRC=ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix'
COUNTS=SRC/'05_counts_2000_hvg_genes_by_cells.mtx.gz'
HALLMARK=ROOT/'jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt'
REACTOME=OLD/'reference/ReactomePathways.gmt'
start=time.time()
with gzip.open(COUNTS,'rb') as f:x=mmread(f).T.tocsr().astype(np.int32)
genes=pd.read_csv(SRC/'05_genes.csv.gz').gene.astype(str).to_numpy()
assert x.shape==(5868,2000) and np.median(np.asarray(x.sum(1)).ravel())==881
ev,v,z=utility.pca(x)
reference=pd.read_csv(ROOT/'jingyuan/tcell_conservative_mp_edge_20261105/tables/original_881_spectrum_with_calls.csv').eigenvalue.to_numpy()[:150]
assert np.allclose(ev,reference,rtol=1e-9,atol=1e-10)
oldload=pd.read_csv(OLD/'tables/original_881_loadings.csv.gz',index_col=0)
assert np.array_equal(oldload.index.to_numpy(),genes)
assert np.allclose(v[:,15:32],oldload.to_numpy(),rtol=1e-8,atol=1e-10)
ranks=np.arange(1,33);detection=np.asarray((x>0).mean(0)).ravel()
pd.DataFrame(v[:,:32],index=genes,columns=[f'PC{r}' for r in ranks]).to_csv(T/'original_881_loadings.csv.gz',index_label='gene')
pd.DataFrame({'rank':ranks,'eigenvalue':ev[:32]}).to_csv(T/'original_eigenvalues.csv',index=False)
frame=run(v[:,:32],genes,detection,ranks,read_sets(HALLMARK,REACTOME),T)
d=frame.loc[frame.top_n.eq(50)].copy()
old=pd.read_csv(OLD/'tables/pathway_enrichment_top50.csv')
keys=['rank','direction','collection','pathway_id']
comparison=old.merge(d,on=keys,suffixes=('_old','_new'),validate='one_to_one')
assert len(comparison)==21250 and len(d)==40000
for col in ['p_hypergeom','p_detection_matched','overlap','pathway_in_background']:
    assert np.allclose(comparison[col+'_old'],comparison[col+'_new'],rtol=1e-8,atol=1e-14)
assert np.array_equal(comparison.overlap_genes_old.fillna(''),comparison.overlap_genes_new.fillna(''))
d['pathway_key']=d.collection+'::'+d.pathway_id.astype(str)
positive=d.loc[d.direction.eq('positive')].drop(columns='direction')
negative=d.loc[d.direction.eq('negative')].drop(columns='direction')
mergekeys=['pathway_key','rank','collection','pathway_id','pathway']
merged=positive.merge(negative,on=mergekeys,suffixes=('_positive','_negative'),validate='one_to_one')
assert len(merged)==625*32
for name in ['detection_matched','hypergeom']:
    ppos=merged[f'p_{name}_positive'].to_numpy();pneg=merged[f'p_{name}_negative'].to_numpy()
    merged[f'p_{name}_either']=np.minimum(1,2*np.minimum(ppos,pneg))
    merged[f'q_{name}_either_global']=bh(merged[f'p_{name}_either'])
    merged[f'best_direction_{name}']=np.where(ppos<=pneg,'positive','negative')
    assert np.allclose(merged[f'q_{name}_either_global'],false_discovery_control(merged[f'p_{name}_either'],method='bh'))
# Retain the conservative dual-null criterion in a single loading direction.
# A tail must have >=3 hits; its joint p is the maximum of its two null p-values.
# Bonferroni min-p over the two tails is valid without assuming independence.
joint=[]
for direction in ['positive','negative']:
    p=np.maximum(merged[f'p_detection_matched_{direction}'],merged[f'p_hypergeom_{direction}'])
    joint.append(np.where(merged[f'overlap_{direction}'].ge(3),p,1.))
merged['p_supported_either']=np.minimum(1,2*np.minimum(*joint))
merged['q_supported_either_global']=bh(merged.p_supported_either)
merged['supported_either']=merged.q_supported_either_global.le(.05)
merged['supported_direction']=np.where(joint[0]<=joint[1],'positive','negative')
assert np.allclose(merged.q_supported_either_global,false_discovery_control(merged.p_supported_either,method='bh'))
assert (merged.q_supported_either_global+1e-14>=merged.q_detection_matched_either_global).all()
assert (merged.q_supported_either_global+1e-14>=merged.q_hypergeom_either_global).all()
merged.to_csv(T/'pathway_enrichment_merged_all625.csv.gz',index=False)
for metric,name in [('q_detection_matched_either_global','merged_detection_adjusted_q'),('q_hypergeom_either_global','merged_ordinary_q'),('q_supported_either_global','merged_dual_null_q'),('supported_either','supported')]:
    wide=merged.pivot(index=['pathway_key','collection','pathway_id','pathway'],columns='rank',values=metric).reindex(columns=ranks)
    wide.columns=[f'PC{r}' for r in ranks];wide.to_csv(T/f'pathway_by_pc_all625_{name}.csv')
sources=[COUNTS,HALLMARK,REACTOME,UTILITY,OLD/'code/enrichment.py',OLD/'tables/pathway_enrichment_top50.csv']
facts=dict(all_numeric_checks_passed=True,n_cells=5868,n_hvg_genes=2000,median_hvg_umi=881,n_pcs=32,n_pathways=625,n_signed_primary_tests=len(d),n_merged_tests=len(merged),n_supported_cells=int(merged.supported_either.sum()),n_supported_pathways=int(merged.loc[merged.supported_either,'pathway_key'].nunique()),original_eigenvalues_reproduced=True,old_pc16_32_loadings_reproduced=True,old_pc16_32_raw_enrichment_reproduced=True,bh_checked_against_scipy=True,elapsed_seconds=time.time()-start)
(W/'enrichment_validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'manifest.json').write_text(json.dumps(dict(sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],pc_sign='Largest absolute loading oriented positive; the merged result is sign-invariant.',merged_color_p='min(1,2*min(p_positive,p_negative)), detection-stratified exact hypergeometric convolution',multiple_testing='BH across 625 pathways x32 PCs =20000 merged tests; all625 pathways are corrected before display selection.',outline_p='For each sign use max(p_detection_stratified,p_ordinary) if overlap>=3, else1. Then min(1,2*min(p_joint_positive,p_joint_negative)); BH across all20000 pairs; q<=0.05.',interpretation='Enrichment of either signed top50 loading tail, not pathway activation or variance contribution. The two tail tests are dependent; Bonferroni union bound does not require independence.',older_q_values='Recomputed under expanded scope and merged-direction hypothesis; raw old p-values reproduced, old figures retained.'),indent=2)+'\n')
print(json.dumps(facts,indent=2),flush=True)
