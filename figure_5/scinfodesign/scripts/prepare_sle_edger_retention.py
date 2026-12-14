#!/usr/bin/env python3
"""Extend frozen SLE thinning to all genes without changing old counts or libraries."""
from __future__ import annotations
import argparse
import gc
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from run_sle_step9_one_time_validation import CELL_TYPES_S3, THINNING_SEED, stable_hash, thin_union, sha256
from run_sle_threshold_retention import load_raw_and_obs
from run_sle_isocost_resource_audit import read_obs_column

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'outputs/200_sle_threshold_retention'
OUT=ROOT/'outputs/203_sle_edger_detection_retention'
FULL='C_FULL_CELLS_FULL_RNA'
MODULES=['Up-Pan','Up-Monocyte','Up-T','Up-B','Down-Pan','Down-Monocyte','Unassigned']

def dump(path, payload):
    path.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')

def conditional_complete(other, retained, classes, n_classes, seed):
    """Exact conditional law: gene counts | preserved per-cell remainder total."""
    rng=np.random.default_rng(seed)
    result=np.zeros((n_classes,other.shape[1]),dtype=np.int64)
    for row, (k, c) in enumerate(zip(retained,classes)):
        if not k:
            continue
        lo,hi=other.indptr[row:row+2]
        values=other.data[lo:hi].astype(np.int64)
        total=int(values.sum())
        if not 0<=k<=total:
            raise ValueError('Invalid conditional remainder')
        draw=values if k==total else rng.multivariate_hypergeometric(values,int(k),method='marginals')
        result[int(c),other.indices[lo:hi]]+=draw
    return result

def self_test():
    other=sp.csr_matrix([[4,3,0,2],[0,1,5,0],[3,0,0,1]],dtype=np.float32)
    classes=np.arange(3)
    for seed in range(30):
        v=conditional_complete(other,np.array([4,3,2]),classes,3,seed)
        np.testing.assert_array_equal(v.sum(axis=1),[4,3,2])
        assert np.all(v>=0) and np.all(v<=other.toarray())
    np.testing.assert_array_equal(conditional_complete(other,np.array([9,6,4]),classes,3,1),other.toarray())
    np.testing.assert_array_equal(conditional_complete(other,np.array([0,0,0]),classes,3,1),np.zeros((3,4)))
    np.testing.assert_array_equal(conditional_complete(other,np.array([4,3,2]),classes,3,111),
                                  conditional_complete(other,np.array([4,3,2]),classes,3,111))
    samples=np.asarray([conditional_complete(other[:1],np.array([4]),np.array([0]),1,s)[0]
                        for s in range(3000)])
    np.testing.assert_allclose(samples.mean(axis=0),np.array([4,3,0,2])*4/9,atol=.06)
    return {'status':'PASS','conditional_support_totals_zero_full_seed_and_expectation_tests':True}

def lock(out):
    path=out/'DE_PROTOCOL_LOCK.json'
    if path.exists():
        raise FileExistsError('Protocol already locked; original outputs must not be overwritten')
    old=json.loads((SOURCE/'PROTOCOL_LOCK.json').read_text())
    for sub in ['qc','source_snapshot','counts','statistics','figures','logs']:
        (out/sub).mkdir(parents=True,exist_ok=True)
    sources={}
    for name in ['PROTOCOL_LOCK.json','TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','GENE_CHECKPOINT.npz',
                 'DATASET_REALIZATION_BY_DONOR.csv','EVALUATION_UNIVERSE_LOCK.csv','CHECKSUMS.sha256']:
        sources[str(SOURCE/name)]=sha256(SOURCE/name)
    for key in ['old_mapping','old_union','table_s3','original_design']:
        p=Path(old['source_paths'][key]); sources[str(p)]=sha256(p)
    for p in (SOURCE/'qc').iterdir():
        if p.is_file():
            sources[str(p)]=sha256(p); shutil.copy2(p,out/'qc'/p.name)
    for name in ['TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','EVALUATION_UNIVERSE_LOCK.csv']:
        shutil.copy2(SOURCE/name,out/name)
    for p in [Path(__file__), ROOT/'scripts/setup_sle_edger.R']:
        shutil.copy2(p,out/'source_snapshot'/p.name); sources[str(p)]=sha256(p)
    protocol={
      'locked_at_utc':datetime.now(timezone.utc).isoformat(),
      'classification':'new exploratory within-study retention analysis; not exact original-paper cohort replication',
      'original_Optimal_unchanged':True,'all_256_donors_retained':True,
      'cohort_limitation':'Current frozen donors include ImmVar controls excluded by original paper case-control analysis; no donor silently removed.',
      'QC':'Reuse author-QC and frozen primary-state scope; no new cell filtering or doublet detection.',
      'sampling':'Same 5 canonical designs, 9 threshold pairs, 3 cell/thinning repeats and exact old union counts/per-cell libraries.',
      'additional_genes':'For each cell, allocate saved other-gene thinned total by multivariate hypergeometric draws from original other-gene counts; exact conditional extension of independent binomial thinning, not expression imputation.',
      'completion_seed':'stable_hash("SLE_EDGER_OTHER_V1|"+rng_id+"|"+donor) mod (2**32-1); independent of old RNG stream',
      'unit':'donor x author_cell_type raw integer pseudobulk; all 11 original broad classes',
      'ancestries':['Asian','European American'],
      'model':'edgeR 4.0.16 negative-binomial quasi-likelihood; TMM; estimateDisp robust=TRUE; glmQLFit robust=TRUE; glmQLFTest disease coefficient; default prior.count=0.125',
      'covariates':'age standardized using frozen ancestry donor scope; frozen Full donor cohort_fraction_1/2/3. No cell-count weights; no sex adjustment in this original-method-inspired primary analysis.',
      'model_rank':'Independent nuisance columns first, then disease; if disease not identifiable or residual df <3 or fewer than 3 nonzero-library donors per group, report not estimable.',
      'donor_missingness':'Zero-library class-specific donors unavailable only for that fit, never globally excluded; all availability reported; no minimum cell-count filter beyond positive library.',
      'gene_filter':'edgeR filterByExpr on Full only, disease group; min.count=10,min.total.count=15,large.n=10,min.prop=0.7; fixed separately per class/ancestry across all designs',
      'library_sizes':'All-gene integer sums; TMM factors refit per design using fixed Full-tested genes.',
      'multiple_testing':'BH within each fixed cell-type/ancestry Full-defined all-gene family, not only plotted or original-paper genes; all-zero low-design genes carry p=1 in BH and NA effect/not estimable status.',
      'DE_rule':{'FDR_strict_less_than':0.05,'absolute_log2FC_strict_greater_than':0.5},
      'reference_panel':'Original-paper gene/cell-type/ancestry DE entries from frozen mapping, irrespective of old WLS panel flag; keep those passing new Full edgeR rule; do not require agreement with original-paper direction, report agreement separately.',
      'retention':'Same-sign DE among locked Full discoveries; reference denominator fixed, unestimable counts as not retained and separately reported.',
      'secondary':'Retention across ALL new Full discoveries in tested transcriptome; effect NRMSE and sign concordance; overlap-based precision is reference agreement, not truth.',
      'figure':'3x3 thresholds; Full and design in each panel, red/blue common log2FC scale, solid=same-sign DE, hollow=not retained with estimate, x=not estimable. Main display repeat 0 fixed before testing.',
      'display_rows':'At most 4 per original module including Unassigned, chosen BEFORE downsample fitting from Full discoveries sorted by abs(logFC), then gene/cell_type/ancestry; equally spaced bin midpoints. All discoveries retained in full supplementary map/table.',
      'repeats':'Report all 3; mean and min-max are sampling variability, not donor confidence intervals; no gene or seed selection using downsample results.',
      'no_guarantee':'No preregistered pass/noninferiority margin; no forced low-fail/high-pass outcome; differing significance is not a direct test of differing effects.',
      'raw_expected_sha256':old['h5ad_expected_sha256'],'source_sha256':sources}
    dump(path,protocol)
    dump(out/'qc/CURRENT_QC_REVIEW.json',{'date_utc':protocol['locked_at_utc'],'both_historical_QC_figures_visually_reviewed':True,
         'mitochondrial_annotation':'13 verified human MT- features','cells_before':1208030,'new_removed':0,'retained':1208030,
         'retained_percent':100.,'reason':'User-approved unchanged author-QC and donor primary-state universe'})
    dump(out/'SELF_TEST.json',self_test())
    return old

def materialize(out):
    old=lock(out)
    target=pd.read_csv(out/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    target.to_csv(out/'COUNTS_DONOR_ORDER.csv',index=False)
    designs=pd.read_csv(out/'THRESHOLD_DESIGNS.csv').drop_duplicates('dataset_id').reset_index(drop=True)
    records=[{'run_id':'full','dataset_id':FULL,'repeat':0}]
    for rep in range(3):
        records.extend({'run_id':f'd{i}_r{rep}','dataset_id':d,'repeat':rep} for i,d in enumerate(designs.dataset_id))
    runs=pd.DataFrame(records); runs.to_csv(out/'RUN_MANIFEST.csv',index=False)
    run_index={(r.dataset_id,r.repeat):i for i,r in enumerate(runs.itertuples(index=False))}
    mapping=pd.read_csv(old['source_paths']['old_mapping'])
    available=mapping.available_in_public_raw_counts.to_numpy(bool)
    gene_raw=mapping.loc[available,'raw_index'].to_numpy(int)
    union_index=np.load(old['source_paths']['old_union'])
    old_genes=np.load(SOURCE/'GENE_CHECKPOINT.npz',allow_pickle=False)
    previous=old_genes['values']; old_dataset=list(old_genes['datasets'].astype(str))
    np.testing.assert_array_equal(old_genes['donor_ids'].astype(str),target.donor_id)
    np.testing.assert_array_equal(old_genes['genes'].astype(str),mapping.gene)
    realization=pd.read_csv(SOURCE/'DATASET_REALIZATION_BY_DONOR.csv',dtype={'donor_id':str}).set_index(['dataset_id','repeat','donor_id'])
    raw,obs,raw_ids=load_raw_and_obs(old,out)
    with h5py.File(old['h5ad_path'],'r') as f:
        symbols=read_obs_column(f['raw/var'],'feature_name')
        ind_cov=read_obs_column(f['obs'],'ind_cov')
    pd.DataFrame({'raw_index':np.arange(len(raw_ids)),'feature_id':raw_ids,'feature_name':symbols}).to_csv(out/'FEATURES.csv',index=False)
    outside=np.setdiff1d(np.arange(raw.shape[1]),union_index)
    with np.load(out/'qc/PRE_FILTER_CELL_METRICS.npz',allow_pickle=False) as z:
        qc_total=np.zeros(raw.shape[0],dtype=np.int64); qc_total[z['raw_row']]=z['total_counts'].astype(np.int64)
        qc_rows=np.sort(z['raw_row'])
    all_selected=[]; replay=[]; metadata=[]; cohort=[]
    counts=np.zeros((len(runs),len(target),len(CELL_TYPES_S3),raw.shape[1]),dtype=np.int32)
    def save_one(a,i,ct_codes,pb,expected_lib,dataset,rep):
        assert np.all(pb>=0) and pb.max()<2**31
        np.testing.assert_array_equal(pb.sum(axis=1),np.bincount(ct_codes,weights=expected_lib,minlength=len(CELL_TYPES_S3)).astype(np.int64))
        counts[a,i]=pb
        lib=pb.sum(axis=1,dtype=np.int64)
        ncells=np.bincount(ct_codes,minlength=len(CELL_TYPES_S3))
        got=np.log1p(1e6*pb[:,gene_raw]/np.maximum(lib[:,None],1)).astype(np.float32)
        got[ncells==0]=np.nan
        prev=previous[rep if dataset!=FULL else 0,old_dataset.index(dataset),i][:,available]
        np.testing.assert_allclose(got,prev,atol=1e-6,rtol=1e-6,equal_nan=True)
        diff=np.abs(got-prev); finite=np.isfinite(diff)
        replay.append({'run_id':runs.iloc[a].run_id,'donor_id':str(target.iloc[i].donor_id),
                       'max_abs_logCPM_difference':float(diff[finite].max()) if finite.any() else 0.,
                       'all_gene_library_total':int(lib.sum())})
        for c,ct in enumerate(CELL_TYPES_S3):
            metadata.append({'run_id':runs.iloc[a].run_id,'dataset_id':dataset,'repeat':rep,'donor_id':str(target.iloc[i].donor_id),
                             'cell_type':ct,'n_cells':int(ncells[c]),'all_gene_library':int(lib[c])})
    for i,meta in target.iterrows():
        donor=str(meta.donor_id)
        rows=np.flatnonzero((obs['donor_id']==donor)&(obs['disease_state']==str(meta.primary_state)))
        assert len(rows)==int(meta.n_primary_cells)
        all_selected.append(rows)
        cohort.append({'donor_id':donor,'is_ImmVar_by_author_ID_rule':bool(np.any(np.char.find(ind_cov[rows].astype(str),'IGTB')>=0))})
        original=raw[rows].tocsr()
        libs=np.asarray(original.sum(axis=1)).ravel().astype(np.int64)
        np.testing.assert_array_equal(libs,qc_total[rows])
        ct=np.asarray([CELL_TYPES_S3.index(x) for x in obs['author_cell_type'][rows]])
        pb=np.vstack([np.asarray(original[ct==c].sum(axis=0)).ravel().astype(np.int64) for c in range(len(CELL_TYPES_S3))])
        save_one(0,i,ct,pb,libs,FULL,0)
        del original
        for rep in range(3):
            seed=old['cell_order_seeds'][rep]
            order=np.asarray(sorted(rows,key=lambda j:(stable_hash(f"{seed}|{donor}|{obs['cell_id'][j]}"),str(obs['cell_id'][j]))))
            max_take=min(int(designs.S_cells_per_donor.max()),len(order))
            order=order[:max_take]
            block=raw[order].tocsr(); lib=np.asarray(block.sum(axis=1)).ravel().astype(np.int64)
            union=block[:,union_index].tocsr(); others=block[:,outside].tocsr()
            codes=np.asarray([CELL_TYPES_S3.index(x) for x in obs['author_cell_type'][order]])
            for d in designs.itertuples(index=False):
                take=min(int(d.S_cells_per_donor),len(rows)); selected=order[:take]
                p=min(1.,float(d.U_UMI_per_cell)/float(lib[:take].mean()))
                rng_id=d.dataset_id if rep==0 else f'{d.dataset_id}|cell_repeat={rep}'
                thin_seed=int((THINNING_SEED+stable_hash(f'{rng_id}|{donor}'))%(2**32-1))
                thin,thin_lib=thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                check=realization.loc[(d.dataset_id,rep,donor)]
                assert int(check.cells)==take
                np.testing.assert_allclose(float(thin_lib.mean()),float(check.achieved_mean_UMI),atol=1e-9,rtol=1e-12)
                remainder=(thin_lib-np.asarray(thin.sum(axis=1)).ravel()).astype(np.int64)
                completion_seed=int(stable_hash(f'SLE_EDGER_OTHER_V1|{rng_id}|{donor}')%(2**32-1))
                pb=np.zeros((len(CELL_TYPES_S3),raw.shape[1]),dtype=np.int64)
                pb[:,outside]=conditional_complete(others[:take].tocsr(),remainder,codes[:take],len(CELL_TYPES_S3),completion_seed)
                pb[:,union_index]=np.vstack([np.asarray(thin[codes[:take]==c].sum(axis=0)).ravel().astype(np.int64) for c in range(len(CELL_TYPES_S3))])
                save_one(run_index[d.dataset_id,rep],i,codes[:take],pb,thin_lib,d.dataset_id,rep)
        if (i+1)%8==0 or i+1==len(target):
            print(f'Frozen all-gene pseudobulk: {i+1}/{len(target)} donors; exact legacy replay passed',flush=True)
    np.testing.assert_array_equal(np.sort(np.concatenate(all_selected)),qc_rows)
    del raw,previous,old_genes; gc.collect()
    pd.DataFrame(replay).to_csv(out/'PSEUDOBULK_REPLAY_AUDIT.csv',index=False)
    pd.DataFrame(metadata).to_csv(out/'SAMPLE_AVAILABILITY.csv',index=False)
    pd.DataFrame(cohort).to_csv(out/'COHORT_SCOPE_AUDIT.csv',index=False)
    for a,run in enumerate(runs.itertuples(index=False)):
        for c,ct in enumerate(CELL_TYPES_S3):
            path=out/'counts'/f'{run.run_id}__{ct}.int32.gz'
            with gzip.open(path,'wb',compresslevel=3) as f:
                f.write(np.ascontiguousarray(counts[a,:,c,:],dtype='<i4').tobytes())
        print('Saved count matrices:',run.run_id,flush=True)
    dump(out/'COUNT_MATRIX_FORMAT.json',{'genes':raw_ids.size,'donors':len(target),'classes':list(CELL_TYPES_S3),
          'storage':'gzip compressed little-endian signed int32; donor-major, gene-minor; in R matrix(readBin(...),nrow=n_genes,ncol=n_donors)',
          'feature_order':'FEATURES.csv','donor_order':'COUNTS_DONOR_ORDER.csv','runs':'RUN_MANIFEST.csv'})
    dump(out/'MATERIALIZATION_STATUS.json',{'status':'PASS','n_runs':len(runs),'n_donors':len(target),
         'n_genes':int(raw_ids.size),'n_original_mapped_genes':int(available.sum()),'old_logCPM_max_abs_difference':max(r['max_abs_logCPM_difference'] for r in replay),
         'all_original_libraries_preserved':True,'all_original_cells_preserved':True,'ImmVar_donors':sum(r['is_ImmVar_by_author_ID_rule'] for r in cohort)})
    print('PASS: all-gene extension, exact frozen expression/library replay, unchanged QC scope',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,default=OUT);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test: print(json.dumps(self_test()))
    else: materialize(a.outdir)
