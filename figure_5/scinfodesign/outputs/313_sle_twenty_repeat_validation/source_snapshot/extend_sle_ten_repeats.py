#!/usr/bin/env python3
"""Five frozen allocations, ten repeats; combine new count and factor work once.

The first three realizations/results are reused byte-for-byte. Replicates
3--9 extend the pre-existing seed rule. No model, price or DE change.
"""
from pathlib import Path
import argparse,gc,gzip,json,shutil
from datetime import datetime,timezone
import h5py
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control,t
import run_sle_monetary_update as price
import run_sle_threshold_retention as run
import run_sle_threshold_retention_fast as fast
import prepare_sle_edger_retention as prep
import run_sle_edger_retention as edger
import plot_sle_edger_retention as deplot
from run_sle_four_arm_comparison import json_out
from run_sle_step9_one_time_validation import CELL_TYPES_S3,THINNING_SEED,stable_hash,sha256,project_mean,pseudobulk_logcpm
from sle_step9_validation_analysis import FULL,PRIMARY,primary_biology_values

ROOT=price.ROOT
OLD=price.OUT
OUT=ROOT/'scinfodesign/outputs/308_sle_ten_repeat_validation'
WORK=Path('/mnt/scinfodesign/sle_ten_repeat_308')
EXT=OUT/'de_extension'
DE=OUT/'de'
NREPS=10
NEWREPS=range(3,10)

def lock():
    if OUT.exists():raise FileExistsError('Preserve prior output; no overwrite')
    original=json.loads((ROOT/'scinfodesign/outputs/306_sle_cost_update_protocol/FROZEN_INFORMATION_MODEL_AUDIT.json').read_text())
    for entry in original['source_files'].values():assert sha256(Path(entry['path']))==entry['sha256']
    OUT.mkdir()
    for n in ['logs','figures','source_snapshot']:(OUT/n).mkdir()
    for n in ['COST_MODEL_LOCK.json','TARGET_DONORS.csv','EVALUATION_UNIVERSE_LOCK.csv','MONETARY_OPTIMUM.json']:
        shutil.copy2(OLD/n,OUT/n)
    shutil.copytree(OLD/'qc',OUT/'qc')
    designs=pd.read_csv(OLD/'THRESHOLD_DESIGNS.csv')
    designs=designs[designs.role.isin(['primary_cost_optimum','old_reference','equal_cost_baseline'])].reset_index(drop=True)
    assert len(designs)==5 and designs.dataset_id.nunique()==5
    designs.to_csv(OUT/'THRESHOLD_DESIGNS.csv',index=False)
    old_protocol=json.loads((OLD/'PROTOCOL_LOCK.json').read_text())
    protocol=dict(old_protocol)
    protocol.update(version='SLE_10_REPEAT_EXTENSION_V1',sampling_repeats=10,
        cell_order_seeds=[20260822+100000*r for r in range(10)],
        first_three_repeats_reused=True,source_previous_output=str(OLD),
        price_and_allocations_changed=False,QC_changed=False,model_changed=False,
        extension_locked_at_utc=datetime.now(timezone.utc).isoformat())
    json_out(OUT/'PROTOCOL_LOCK.json',protocol)
    extension=dict(locked_at_utc=protocol['extension_locked_at_utc'],
        reason='User-requested precision improvement after observing the first three repeats; not preregistered independent validation',
        allocation_selection='All five previously defined main allocations; no exclusion by previous recovery',
        source_dataset_ids=designs.dataset_id.tolist(),new_repeats=list(NEWREPS),
        primary_outcome='Same-sign DE recovery of the same fixed 502 Full-reference associations',
        point_rule='FDR<0.05 and abs(log2FC)>0.5 and same direction; denominator never reduced',
        main_display_repeat=0,main_display_rows_unchanged=True,
        paired_comparisons='All four other allocations minus RMT within each repeat; mean, SD, Monte Carlo SE and descriptive 95% t interval over seed variability only',
        equivalence_claim=False,population_inference_from_seed_repeats=False,
        bootstrap='Original 1000 paired disease-by-ancestry donor draws for information and WLS sentinels per repeat; not edgeR DE bootstrap',
        sensitivity='Existing nine-requirement grid and price sensitivities retained with original three repeats, explicitly labeled',
        resource_report='Observed molecular means vs planned target means; never label inverse-bridge values as observed FASTQ reads',
        same_budget='Same planned modeled preparation+sequencing cost; achieved source-capped resources reported separately',
        fixed_reaction_case='If preparation is an unchanged constant, reads-optimal historical design is also the cost minimizer; no new mixing assumption',
        no_price_seed_threshold_or_gene_selection_by_new_outcomes=True,
        previous_result_hashes={n:sha256(OLD/n) for n in ['ALL_DESIGN_RESULTS.csv','THRESHOLD_DESIGNS.csv','POOLED_CELL_UMI_METRICS.csv','COST_MODEL_LOCK.json']},
        wrapper_sha256=sha256(Path(__file__)))
    json_out(OUT/'TEN_REPEAT_EXTENSION_LOCK.json',extension)
    for p in [Path(__file__),Path(run.__file__),Path(prep.__file__),Path(edger.RSCRIPT)]:shutil.copy2(p,OUT/'source_snapshot'/p.name)
    json_out(OUT/'SELF_TEST.json',prep.self_test())
    for base in [EXT,DE]:
        for n in ['statistics','logs','source_snapshot']:(base/n).mkdir(parents=True,exist_ok=True)
        (base/'environment').symlink_to(OLD/'de/environment',target_is_directory=True)
        for n in ['FULL_DISCOVERIES_LOCK.csv','DISPLAY_ROWS_LOCK.csv','REFERENCE_AND_DISPLAY_LOCK.json']:
            shutil.copy2(OLD/'de'/n,base/n)
        shutil.copy2(OUT/'TARGET_DONORS.csv',base/'COUNTS_DONOR_ORDER.csv')
        for pat in ['full__*.csv.gz','family__*.csv']:
            for p in (OLD/'de/statistics').glob(pat):shutil.copy2(p,base/'statistics'/p.name)
    old_runs=pd.read_csv(OLD/'de/RUN_MANIFEST.csv')
    reused=old_runs[old_runs.dataset_id.isin(designs.dataset_id)|old_runs.dataset_id.eq(FULL)].copy()
    assert len(reused)==16
    prefixes={d:str(reused[reused.dataset_id.eq(d)&reused['repeat'].eq(0)].run_id.iloc[0]).rsplit('_r',1)[0] for d in designs.dataset_id}
    new=pd.DataFrame([dict(run_id=f'{prefixes[d]}_r{r}',dataset_id=d,repeat=r) for r in NEWREPS for d in designs.dataset_id])
    new.to_csv(EXT/'RUN_MANIFEST.csv',index=False)
    pd.concat([reused,new],ignore_index=True).to_csv(DE/'RUN_MANIFEST.csv',index=False)
    for r in reused.itertuples():
        if r.run_id=='full':continue
        for pat in [f'{r.run_id}__*.csv.gz',f'audit__{r.run_id}__*.csv',f'donors__{r.run_id}__*.csv',f'model__{r.run_id}__*.csv']:
            for p in (OLD/'de/statistics').glob(pat):shutil.copy2(p,DE/'statistics'/p.name)
    WORK.mkdir(parents=True,exist_ok=True);(WORK/'counts').mkdir(exist_ok=True)
    (EXT/'counts').symlink_to(WORK/'counts',target_is_directory=True)
    json_out(OUT/'PLANNING_LOCK_CHECKSUMS.json',{n:sha256(OUT/n) for n in ['PROTOCOL_LOCK.json','COST_MODEL_LOCK.json','TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','EVALUATION_UNIVERSE_LOCK.csv','TEN_REPEAT_EXTENSION_LOCK.json']})
    run.REPEATS=10;run.freeze_execution(OUT)
    print('LOCKED five unchanged designs and all ten seed streams',flush=True)

def materialize():
    protocol=run.checked_protocol(OUT)
    assert not (OUT/'MATERIALIZATION_STATUS.json').exists()
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    designs=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv')
    datasets=designs.dataset_id.tolist()+[FULL];di={d:i for i,d in enumerate(datasets)}
    old_genes=np.load(OLD/'GENE_CHECKPOINT.npz',allow_pickle=False)
    old_names=old_genes['datasets'].astype(str).tolist();old_indices=[old_names.index(d) for d in datasets]
    previous=old_genes['values']
    genes=np.full((10,len(datasets),len(target),len(CELL_TYPES_S3),len(old_genes['genes'])),np.nan,np.float32)
    genes[:3]=previous[:,old_indices];genes[:,di[FULL]]=previous[0,old_names.index(FULL)]
    mapped=old_genes['mapped'].copy();gene_names=old_genes['genes'].astype(str).copy()
    np.testing.assert_array_equal(old_genes['donor_ids'].astype(str),target.donor_id)
    means={};cells={};abundance={}
    with np.load(OLD/'FACTOR_CHECKPOINT.npz',allow_pickle=False) as f:
        for m in run.MODES:
            z=f[m+'__mean'];means[m]=np.full((10,len(datasets),len(target),z.shape[-1]),np.nan)
            cells[m]=np.zeros((10,len(datasets),len(target)),int);abundance[m]=np.zeros_like(cells[m],float)
            for part,obj in [('mean',means[m]),('cells',cells[m]),('abundance',abundance[m])]:
                old=f[m+'__'+part];obj[:3]=old[:,old_indices];obj[:,di[FULL]]=old[0,old_names.index(FULL)]
    old_bio=pd.read_csv(OLD/'DONOR_BIOLOGY_SUMMARIES.csv',dtype={'donor_id':str})
    bio=old_bio[old_bio.dataset_id.isin(datasets)].to_dict('records')
    full=old_bio[old_bio.dataset_id.eq(FULL)&old_bio['repeat'].eq(0)].to_dict('records')
    bio.extend(dict(row,repeat=r) for r in NEWREPS for row in full)
    realization=pd.read_csv(OLD/'DATASET_REALIZATION_BY_DONOR.csv',dtype={'donor_id':str})
    realizations=realization[realization.dataset_id.isin(designs.dataset_id)].to_dict('records')
    mapping=pd.read_csv(protocol['source_paths']['old_mapping'])
    table=pd.read_csv(protocol['source_paths']['table_s3']);np.testing.assert_array_equal(table.gene,gene_names)
    gene_raw=mapping.loc[mapped,'raw_index'].to_numpy(int)
    union_index=np.load(protocol['source_paths']['old_union']);union_lookup={v:j for j,v in enumerate(union_index)}
    gene_pos=np.array([union_lookup[v] for v in gene_raw])
    raw,obs,raw_ids=run.load_raw_and_obs(protocol,OUT);raw_lookup={g:j for j,g in enumerate(raw_ids)}
    outside=np.setdiff1d(np.arange(raw.shape[1]),union_index)
    with np.load(OUT/'qc/PRE_FILTER_CELL_METRICS.npz',allow_pickle=False) as z:
        qc_total=np.zeros(raw.shape[0],np.int64);qc_total[z['raw_row']]=z['total_counts'].astype(np.int64)
        qc_rows=np.sort(z['raw_row'])
    q=pd.read_csv(protocol['source_paths']['q_parameters']);q=q[q.downstream_eligible]
    bases={}
    for m in run.MODES:
        with np.load(protocol['source_paths']['basis_'+m],allow_pickle=True) as z:
            ids=q.loc[q['mode'].eq(m),'factor_id'].astype(str).to_numpy()
            pos=[list(z['factor_ids'].astype(str)).index(i) for i in ids]
            bases[m]=dict(mean=z['mean'].astype(float),sd=z['sd'].astype(float),loadings=z['loadings'][:,pos].astype(float),
                pos=np.array([union_lookup[raw_lookup[g]] for g in z['features'].astype(str)]))
    std=pd.read_csv(protocol['source_paths']['module_reference']);np.testing.assert_array_equal(std.gene,table.gene)
    up_pan=table.Module.eq('Up-Pan').to_numpy();up_mono=table.Module.eq('Up-Monocyte').to_numpy()
    new_runs=pd.read_csv(EXT/'RUN_MANIFEST.csv');ri={(r.dataset_id,r.repeat):i for i,r in enumerate(new_runs.itertuples())}
    work=WORK/'new_pseudobulk_workspace.int32'
    if work.exists():raise FileExistsError(work)
    counts=np.memmap(work,dtype=np.int32,mode='w+',shape=(len(new_runs),256,len(CELL_TYPES_S3),raw.shape[1]))
    metadata=[];hist={};seen_rows=[];replays=[]
    for i,meta in target.iterrows():
        donor=str(meta.donor_id)
        rows=np.flatnonzero((obs['donor_id']==donor)&(obs['disease_state']==str(meta.primary_state)))
        assert len(rows)==int(meta.n_primary_cells);seen_rows.append(rows)
        for rep in NEWREPS:
            seed=protocol['cell_order_seeds'][rep]
            order=np.array(sorted(rows,key=lambda j:(stable_hash(f"{seed}|{donor}|{obs['cell_id'][j]}"),str(obs['cell_id'][j]))))
            order=order[:min(int(designs.S_cells_per_donor.max()),len(order))]
            block=raw[order].tocsr();lib=np.asarray(block.sum(axis=1)).ravel().astype(np.int64)
            np.testing.assert_array_equal(lib,qc_total[order])
            union=block[:,union_index].tocsr();other=block[:,outside].tocsr()
            author=obs['author_cell_type'][order];cov=obs['ct_cov'][order]
            codes=np.array([CELL_TYPES_S3.index(x) for x in author])
            for d in designs.itertuples():
                take=min(int(d.S_cells_per_donor),len(rows));ds=d.dataset_id;a=di[ds]
                available=float(lib[:take].mean());p=min(1.,float(d.U_UMI_per_cell)/available)
                rng_id=f'{ds}|cell_repeat={rep}'
                thin_seed=int((THINNING_SEED+stable_hash(f'{rng_id}|{donor}'))%(2**32-1))
                thin,thin_lib=run.thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                if i in (0,127,255) and rep==3:
                    independent,ind_lib=prep.thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                    np.testing.assert_array_equal(ind_lib,thin_lib)
                    assert (independent!=thin).nnz==0
                masks={'global':np.ones(take,bool),'local_T4_naive':cov[:take]=='T4_naive',
                    'local_CytoT_GZMHplus':cov[:take]=='CytoT_GZMH+','local_cM':author[:take]=='cM'}
                for m,mask in masks.items():
                    n=int(mask.sum());cells[m][rep,a,i]=n;abundance[m][rep,a,i]=n/take
                    if n:
                        b=bases[m];means[m][rep,a,i]=project_mean(thin[mask].tocsr(),thin_lib[mask],b['pos'],b['mean'],b['sd'],b['loadings'])
                for c,ct in enumerate(CELL_TYPES_S3):genes[rep,a,i,c,mapped]=pseudobulk_logcpm(thin,thin_lib,author[:take]==ct,gene_pos)
                zscore=(genes[rep,a,i,CELL_TYPES_S3.index('cM')].astype(float)-std.pilot_cM_logCPM_mean.to_numpy())/std.pilot_cM_logCPM_sd.to_numpy()
                record=meta.to_dict();record.update(dataset_id=ds,repeat=rep,global_cells=take,cells_cM=int(masks['local_cM'].sum()),
                    fraction_T4_naive=float(masks['local_T4_naive'].mean()),fraction_CytoT_GZMHplus=float(masks['local_CytoT_GZMHplus'].mean()),
                    fraction_cM=float(masks['local_cM'].mean()),module_Up_Pan=run.nanmean_safe(zscore[up_pan]),
                    module_Up_Monocyte=run.nanmean_safe(zscore[up_mono]),achieved_mean_UMI=float(thin_lib.mean()),under_depth=available<d.U_UMI_per_cell-1e-8)
                bio.append(record)
                realizations.append(dict(dataset_id=ds,repeat=rep,donor_id=donor,cells=take,target_U=d.U_UMI_per_cell,
                    under_cell_capacity=take<d.S_cells_per_donor,full_mean_UMI_selected_cells=available,
                    thinning_probability=p,achieved_mean_UMI=float(thin_lib.mean()),under_depth=available<d.U_UMI_per_cell-1e-8,
                    cells_T4_naive=int(masks['local_T4_naive'].sum()),cells_CytoT_GZMHplus=int(masks['local_CytoT_GZMHplus'].sum()),cells_cM=int(masks['local_cM'].sum())))
                add=np.bincount(np.asarray(thin_lib,dtype=np.int64));key=(ds,rep)
                previous_hist=hist.get(key,np.zeros(1,np.int64))
                if len(previous_hist)<len(add):previous_hist=np.pad(previous_hist,(0,len(add)-len(previous_hist)))
                previous_hist[:len(add)]+=add;hist[key]=previous_hist
                remainder=(thin_lib-np.asarray(thin.sum(axis=1)).ravel()).astype(np.int64)
                completion_seed=int(stable_hash(f'SLE_EDGER_OTHER_V1|{rng_id}|{donor}')%(2**32-1))
                pb=np.zeros((len(CELL_TYPES_S3),raw.shape[1]),np.int64)
                pb[:,outside]=prep.conditional_complete(other[:take],remainder,codes[:take],len(CELL_TYPES_S3),completion_seed)
                pb[:,union_index]=np.vstack([np.asarray(thin[codes[:take]==c].sum(axis=0)).ravel().astype(np.int64) for c in range(len(CELL_TYPES_S3))])
                assert pb.min()>=0 and pb.max()<2**31
                libraries=pb.sum(axis=1)
                np.testing.assert_array_equal(libraries,np.bincount(codes[:take],weights=thin_lib,minlength=len(CELL_TYPES_S3)).astype(np.int64))
                got=np.log1p(1e6*pb[:,gene_raw]/np.maximum(libraries[:,None],1)).astype(np.float32)
                ncells=np.bincount(codes[:take],minlength=len(CELL_TYPES_S3));got[ncells==0]=np.nan
                np.testing.assert_allclose(got,genes[rep,a,i][:,mapped],atol=1e-6,rtol=1e-6,equal_nan=True)
                replays.append(dict(donor_id=donor,repeat=rep,dataset_id=ds,max_logCPM_error=float(np.nanmax(np.abs(got-genes[rep,a,i][:,mapped])))))
                slot=ri[ds,rep];counts[slot,i]=pb
                for c,ct in enumerate(CELL_TYPES_S3):metadata.append(dict(run_id=new_runs.iloc[slot].run_id,dataset_id=ds,repeat=rep,
                    donor_id=donor,cell_type=ct,n_cells=int(ncells[c]),all_gene_library=int(libraries[c])))
        if (i+1)%8==0 or i+1==len(target):print(f'Combined extension: {i+1}/256 donors; 5 arms x 7 new repeats',flush=True)
    np.testing.assert_array_equal(np.sort(np.concatenate(seen_rows)),qc_rows)
    del raw,counts;gc.collect()
    np.testing.assert_array_equal(genes[:3],previous[:,old_indices])
    np.savez_compressed(OUT/'GENE_CHECKPOINT.npz',values=genes,datasets=np.array(datasets),donor_ids=target.donor_id.to_numpy(str),
        genes=gene_names,mapped=mapped,cell_types=np.array(CELL_TYPES_S3))
    payload=dict(datasets=np.array(datasets),donor_ids=target.donor_id.to_numpy(str))
    for m in run.MODES:payload.update({m+'__mean':means[m],m+'__cells':cells[m],m+'__abundance':abundance[m]})
    np.savez_compressed(OUT/'FACTOR_CHECKPOINT.npz',**payload)
    pd.DataFrame(bio).to_csv(OUT/'DONOR_BIOLOGY_SUMMARIES.csv',index=False)
    pd.DataFrame(realizations).to_csv(OUT/'DATASET_REALIZATION_BY_DONOR.csv',index=False)
    pd.DataFrame(replays).to_csv(EXT/'PSEUDOBULK_REPLAY_AUDIT.csv',index=False)
    pooled=pd.read_csv(OLD/'POOLED_CELL_UMI_METRICS.csv');poolrows=pooled[pooled.dataset_id.isin(designs.dataset_id)].to_dict('records')
    for (ds,rep),h in hist.items():
        n=int(h.sum());cum=np.cumsum(h)
        median=(np.searchsorted(cum,(n-1)//2+1)+np.searchsorted(cum,n//2+1))/2
        total=int(h@np.arange(len(h),dtype=np.int64))
        poolrows.append(dict(dataset_id=ds,repeat=rep,cells=n,total_UMI=total,mean_UMI=total/n,pooled_cell_median_UMI=median))
    pd.DataFrame(poolrows).to_csv(OUT/'POOLED_CELL_UMI_METRICS.csv',index=False)
    for base in [EXT,DE]:
        for n in ['FEATURES.csv','COUNT_MATRIX_FORMAT.json','COHORT_SCOPE_AUDIT.csv']:
            shutil.copy2(OLD/'de'/n,base/n)
    pd.DataFrame(metadata).to_csv(EXT/'SAMPLE_AVAILABILITY.csv',index=False)
    old_samples=pd.read_csv(OLD/'de/SAMPLE_AVAILABILITY.csv',dtype={'donor_id':str})
    reused_runs=pd.read_csv(DE/'RUN_MANIFEST.csv');oldids=reused_runs[reused_runs['repeat'].lt(3)].run_id
    pd.concat([old_samples[old_samples.run_id.isin(oldids)],pd.DataFrame(metadata)],ignore_index=True).to_csv(DE/'SAMPLE_AVAILABILITY.csv',index=False)
    shape=(len(new_runs),256,len(CELL_TYPES_S3),len(raw_ids))
    counts=np.memmap(work,dtype=np.int32,mode='r',shape=shape)
    for a,r in enumerate(new_runs.itertuples()):
        for c,ct in enumerate(CELL_TYPES_S3):
            with gzip.open(EXT/'counts'/f'{r.run_id}__{ct}.int32.gz','wb',compresslevel=3) as f:
                f.write(np.ascontiguousarray(counts[a,:,c,:],dtype='<i4').tobytes())
        print('Saved new count run:',r.run_id,flush=True)
    json_out(OUT/'MATERIALIZATION_STATUS.json',dict(status='PASS',donors=256,first_three_repeats_exactly_reused=True,
        new_runs=35,repeats=10,scope_unchanged=True,conditional_completion_replay_max_error=max(x['max_logCPM_error'] for x in replays)))
    print('PASS: all new counts, libraries, factors and fixed-gene expressions validated',flush=True)

def fit(workers):
    assert json.loads((OUT/'MATERIALIZATION_STATUS.json').read_text())['status']=='PASS'
    original=json.loads((OLD/'de/EDGE_R_EXECUTION_LOCK.json').read_text())
    assert sha256(edger.RSCRIPT)==original['R_sha256']
    edger.launch(EXT,'designs',workers)
    for p in (EXT/'statistics').iterdir():
        destination=DE/'statistics'/p.name
        if not destination.exists():destination.symlink_to(p)
    json_out(OUT/'EDGER_STATUS.json',dict(status='PASS',new_runs=35,reused_runs=16,original_R_source_unchanged=True))

def analyze():
    run.REPEATS=10;run.evaluator=price.evaluator
    fast.verify_equivalence(OUT);fast.install();run.analyze(OUT)
    bio=pd.read_csv(OUT/'DONOR_BIOLOGY_SUMMARIES.csv',dtype={'donor_id':str})
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    rows=[]
    for (rep,ds),f in bio.groupby(['repeat','dataset_id'],sort=False):
        f=f.sort_values('donor_id').reset_index(drop=True)
        np.testing.assert_array_equal(f.donor_id,target.donor_id)
        for ep,(x,w,kind) in primary_biology_values(ds,{ds:f}).items():
            for fit in (fast.meta_wls(x,w,target) if kind=='wls' else fast.correlation(x,w,target)):
                rows.append(dict(dataset_id=ds,repeat=rep,endpoint_id=ep,weighting='original_arm_specific',**fit))
    pd.DataFrame(rows).to_csv(OUT/'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv',index=False)

def summarize():
    assert json.loads((OUT/'EDGER_STATUS.json').read_text())['status']=='PASS'
    ref=pd.read_csv(DE/'FULL_DISCOVERIES_LOCK.csv');assert len(ref)==502
    runs=pd.read_csv(DE/'RUN_MANIFEST.csv');assert len(runs)==51
    frames=[];metrics=[];audit=[]
    for r in runs.itertuples():
        result=deplot.read_run(DE,r.run_id)
        for (ct,anc),f in result.groupby(['cell_type','ancestry']):
            np.testing.assert_allclose(false_discovery_control(f.PValue.to_numpy(),method='bh'),f.FDR,rtol=1e-8,atol=1e-12)
            np.testing.assert_array_equal(f.is_DE,f.status.eq('estimable')&f.FDR.lt(.05)&f.logFC.abs().gt(.5))
            audit.append(dict(run_id=r.run_id,cell_type=ct,ancestry=anc,n=len(f),status='PASS'))
        f=deplot.compare(ref,result);f['dataset_id']=r.dataset_id;f['repeat']=r.repeat;frames.append(f)
        metrics.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,**deplot.metrics(f)))
        print('Audited DE',r.run_id,flush=True)
    allrows=pd.concat(frames,ignore_index=True);metrics=pd.DataFrame(metrics)
    allrows.to_csv(OUT/'DE_ASSOCIATIONS_ALL_TEN_REPEATS.csv',index=False)
    metrics.to_csv(OUT/'DE_METRICS_ALL_TEN_REPEATS.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'BH_AUDIT.csv',index=False)
    old=pd.read_csv(OLD/'de/DETECTION_RETENTION_ALL_REPEATS.csv')
    check=allrows[allrows['repeat'].lt(3)].merge(old,on=['reference_id','dataset_id','repeat'],suffixes=('_new','_old'),validate='one_to_one')
    assert len(check)==502*16
    # The R output files are reused byte-for-byte; the old aggregate CSV has
    # one extra floating-point text round trip. Preserve decisions exactly.
    for c in ['logFC','FDR','PValue']:np.testing.assert_allclose(check[c+'_new'],check[c+'_old'],atol=1e-14,rtol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(check.retained_new,check.retained_old)
    avg=metrics[metrics.dataset_id.ne(FULL)].groupby('dataset_id').agg(recovery_mean=('retention_fraction','mean'),
        recovery_SD=('retention_fraction','std'),recovery_min=('retention_fraction','min'),recovery_max=('retention_fraction','max'),
        n_repeats=('repeat','nunique'),effect_NRMSE_mean=('logFC_NRMSE_available','mean'),
        direction_agreement_min=('same_direction_fraction_fixed_denominator','min')).reset_index()
    table=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv').merge(avg,on='dataset_id',validate='one_to_one')
    assert table.n_repeats.eq(10).all();table.to_csv(OUT/'MAIN_DESIGN_RESULTS_TEN_REPEATS.csv',index=False)
    primary=table[table.role.eq('primary_cost_optimum')].dataset_id.iloc[0]
    pivot=metrics[metrics.dataset_id.ne(FULL)].pivot(index='repeat',columns='dataset_id',values='retention_fraction')
    contrasts=[];long=[]
    for row in table[table.dataset_id.ne(primary)].itertuples():
        diff=(pivot[row.dataset_id]-pivot[primary])*100
        se=float(diff.std(ddof=1)/np.sqrt(10));half=float(t.ppf(.975,9)*se)
        contrasts.append(dict(comparator_id=row.dataset_id,contrast='comparator minus RMT',n_repeats=10,
            mean_difference_pp=float(diff.mean()),SD_difference_pp=float(diff.std(ddof=1)),Monte_Carlo_SE_pp=se,
            seed_only_MC_t_CI95_low_pp=float(diff.mean()-half),seed_only_MC_t_CI95_high_pp=float(diff.mean()+half),
            comparator_higher_repeats=int((diff>0).sum()),ties=int((diff==0).sum()),
            scope='Conditional sampling variability on this fixed cohort, not donor-population CI or equivalence evidence'))
        long.extend(dict(repeat=int(rep),comparator_id=row.dataset_id,difference_pp=float(v)) for rep,v in diff.items())
    pd.DataFrame(contrasts).to_csv(OUT/'PAIRED_RECOVERY_CONTRASTS.csv',index=False)
    pd.DataFrame(long).to_csv(OUT/'PAIRED_RECOVERY_DIFFERENCES.csv',index=False)
    json_out(OUT/'DE_SUMMARY_AUDIT.json',dict(status='PASS',unchanged_reference=502,repeats=10,
        first_three_exact_replay_rows=len(check),BH_families=len(audit),all_comparators_reported=True))
    print(table[['threshold_id','recovery_mean','recovery_SD']].to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['lock','materialize','fit','analyze','summarize'],required=True)
    p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    {'lock':lock,'materialize':materialize,'fit':lambda:fit(a.workers),'analyze':analyze,'summarize':summarize}[a.stage]()

if __name__=='__main__':main()
