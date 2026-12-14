#!/usr/bin/env python3
"""Extend the three current allocations from ten to twenty frozen seed streams.

Existing results/checkpoints are reused; new repeats are 10..19 (zero-based).
The old, audited materializer is adapted only in its array/repeat bounds.
No fit specification, cost, eligibility, resource allocation or RNG rule changes.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,inspect,json,os,shutil,subprocess,sys,time
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control,t
import extend_sle_ten_repeats as previous
import run_sle_threshold_retention as run
import run_sle_threshold_retention_fast as fast
import run_sle_monetary_update as price
import prepare_sle_edger_retention as prep
import run_sle_edger_retention as edger
import plot_sle_edger_retention as deplot
from sle_step9_validation_analysis import FULL,primary_biology_values
from run_sle_step9_one_time_validation import CELL_TYPES_S3,sha256
from run_sle_four_arm_comparison import json_out

ROOT=price.ROOT
OLD=ROOT/'scinfodesign/outputs/308_sle_ten_repeat_validation'
PUBLIC=ROOT/'scinfodesign/outputs/312_sle_reference_costs_USD'
OUT=ROOT/'scinfodesign/outputs/313_sle_twenty_repeat_validation'
WORK=Path('/mnt/scinfodesign/sle_twenty_repeat_313')
EXT=OUT/'de_extension';DE=OUT/'de'
NREPS=20;NEWREPS=range(10,20)
PRIMARY='T_S871_U2126.869771'
MAP={'G0.75_L0.60':'RMT','depth_priority':'Deeper','cells_priority':'More cells'}

def lock():
    if OUT.exists():raise FileExistsError('Keep completed and earlier runs immutable')
    audit=json.loads((ROOT/'scinfodesign/outputs/306_sle_cost_update_protocol/FROZEN_INFORMATION_MODEL_AUDIT.json').read_text())
    for entry in audit['source_files'].values():assert sha256(Path(entry['path']))==entry['sha256']
    for n in ['logs','figures','source_snapshot']:(OUT/n).mkdir(parents=True,exist_ok=True)
    for n in ['COST_MODEL_LOCK.json','TARGET_DONORS.csv','EVALUATION_UNIVERSE_LOCK.csv','MONETARY_OPTIMUM.json']:
        shutil.copy2(OLD/n,OUT/n)
    for n in ['COST_MODEL_LOCK_USD.json','CURRENCY_CONVERSION.json']:shutil.copy2(PUBLIC/n,OUT/n)
    shutil.copytree(OLD/'qc',OUT/'qc')
    designs=pd.read_csv(OLD/'THRESHOLD_DESIGNS.csv');designs=designs[designs.threshold_id.isin(MAP)].copy()
    assert len(designs)==3;designs.to_csv(OUT/'THRESHOLD_DESIGNS.csv',index=False)
    # The point replay refers to these current allocations, not the historical
    # reads-only allocation. This reference is never used for fitting.
    ref=pd.read_csv(OLD/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    ref=ref[ref['repeat'].eq(0)&ref.dataset_id.isin([PRIMARY,FULL])][['dataset_id','mode','I_observed_plugin']]
    ref.rename(columns={'I_observed_plugin':'I_observed'}).to_csv(OUT/'TEN_REPEAT_INFORMATION_REPLAY_REFERENCE.csv',index=False)
    protocol=json.loads((OLD/'PROTOCOL_LOCK.json').read_text())
    protocol.update(version='SLE_20_REPEAT_EXTENSION_THREE_CURRENT_ALLOCATIONS_V1',sampling_repeats=NREPS,
        cell_order_seeds=[20260822+100000*r for r in range(NREPS)],
        extension_locked_at_utc=datetime.now(timezone.utc).isoformat(),first_ten_repeats_reused=True,
        primary_evaluated_design=PRIMARY,source_previous_output=str(OLD))
    protocol['source_paths']['old_RI']=str(OUT/'TEN_REPEAT_INFORMATION_REPLAY_REFERENCE.csv')
    protocol['source_sha256']['old_RI']=sha256(OUT/'TEN_REPEAT_INFORMATION_REPLAY_REFERENCE.csv')
    json_out(OUT/'PROTOCOL_LOCK.json',protocol)
    extension=dict(n_repeats=NREPS,new_repeats=list(NEWREPS),n_current_allocations=3,
        current_names=list(MAP.values()),reason='User-requested increase after observing ten repeats; not preregistered independent validation',
        invariant='Frozen information model, prices, three allocations, donor/QC universe, functions and statistical decisions',
        first_ten_reused=True,seed_rule='20260822 + 100000 * zero_based_repeat; unchanged canonical-design molecule RNG',
        stopping_rule='Finish all twenty repeats; no selection of repeats or tuning by outcomes',
        donor_bootstraps_per_repeat=1000,main_clinical_and_example_repeat=0,
        grid_and_price_sensitivity_repeats_unchanged=3,
        display_change='Remove only the cost-breakdown subplot in main D; cost breakdown remains in Table S4',
        currency='USD; existing fixed conversion retained; internal historical checkpoints keep explicit EUR source fields',
        source_checksums={n:sha256(OLD/n) for n in ['GENE_CHECKPOINT.npz','FACTOR_CHECKPOINT.npz',
            'DE_METRICS_ALL_TEN_REPEATS.csv','DE_ASSOCIATIONS_ALL_TEN_REPEATS.csv','BIOLOGICAL_SENTINEL_EFFECTS.csv',
            'INFORMATION_AND_FIXED_SCORE_METRICS.csv']},wrapper_sha256=sha256(Path(__file__)))
    json_out(OUT/'TWENTY_REPEAT_EXTENSION_LOCK.json',extension)
    for p in [Path(__file__),Path(previous.__file__),Path(run.__file__),Path(fast.__file__),Path(edger.RSCRIPT)]:
        shutil.copy2(p,OUT/'source_snapshot'/p.name)
    for base in [EXT,DE]:
        for n in ['statistics','logs','source_snapshot']:(base/n).mkdir(parents=True,exist_ok=True)
        (base/'environment').symlink_to(OLD/'de/environment',target_is_directory=True)
        for n in ['FULL_DISCOVERIES_LOCK.csv','DISPLAY_ROWS_LOCK.csv','REFERENCE_AND_DISPLAY_LOCK.json']:
            shutil.copy2(OLD/'de'/n,base/n)
        shutil.copy2(OUT/'TARGET_DONORS.csv',base/'COUNTS_DONOR_ORDER.csv')
        for pat in ['full__*.csv.gz','family__*.csv']:
            for p in (OLD/'de/statistics').glob(pat):(base/'statistics'/p.name).symlink_to(p.resolve())
    oldruns=pd.read_csv(OLD/'de/RUN_MANIFEST.csv')
    reused=oldruns[oldruns.dataset_id.isin(designs.dataset_id)|oldruns.dataset_id.eq(FULL)].copy()
    assert len(reused)==31
    prefixes={d:str(reused[reused.dataset_id.eq(d)&reused['repeat'].eq(0)].run_id.iloc[0]).rsplit('_r',1)[0] for d in designs.dataset_id}
    new=pd.DataFrame([dict(run_id=f'{prefixes[d]}_r{r}',dataset_id=d,repeat=r) for r in NEWREPS for d in designs.dataset_id])
    new.to_csv(EXT/'RUN_MANIFEST.csv',index=False)
    pd.concat([reused,new],ignore_index=True).to_csv(DE/'RUN_MANIFEST.csv',index=False)
    for r in reused.itertuples():
        if r.run_id=='full':continue
        for pat in [f'{r.run_id}__*.csv.gz',f'audit__{r.run_id}__*.csv',f'donors__{r.run_id}__*.csv',f'model__{r.run_id}__*.csv']:
            for p in (OLD/'de/statistics').glob(pat):(DE/'statistics'/p.name).symlink_to(p.resolve())
    WORK.mkdir(parents=True,exist_ok=True);(WORK/'counts').mkdir(exist_ok=True)
    (EXT/'counts').symlink_to(WORK/'counts',target_is_directory=True)
    json_out(OUT/'PLANNING_LOCK_CHECKSUMS.json',{n:sha256(OUT/n) for n in ['PROTOCOL_LOCK.json','COST_MODEL_LOCK.json',
        'TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','EVALUATION_UNIVERSE_LOCK.csv','TWENTY_REPEAT_EXTENSION_LOCK.json']})
    run.REPEATS=NREPS;run.freeze_execution(OUT)
    print('LOCKED three unchanged allocations: ten reused plus ten new repeats',flush=True)

def materialize():
    source=inspect.getsource(previous.materialize)
    changes=[('np.full((10,','np.full((20,'),('np.zeros((10,','np.zeros((20,'),
        ('genes[:3]','genes[:10]'),('obj[:3]','obj[:10]'),('rep==3','rep==10'),
        ("['repeat'].lt(3)","['repeat'].lt(10)"),
        ('5 arms x 7 new repeats','3 arms x 10 new repeats'),
        ('first_three_repeats_exactly_reused=True','first_ten_repeats_exactly_reused=True'),
        ('new_runs=35,repeats=10','new_runs=30,repeats=20')]
    for old,new in changes:
        assert old in source,old;source=source.replace(old,new)
    # Only repeat bounds/labels have changed; all RNG, counts, projection,
    # denominator and conditional-completion statements remain the old code.
    (OUT/'source_snapshot/materialize_twenty_expanded.py').write_text(source)
    namespace=dict(vars(previous));namespace.update(OUT=OUT,OLD=OLD,WORK=WORK,EXT=EXT,DE=DE,NEWREPS=NEWREPS,NREPS=NREPS)
    exec(compile(source,str(OUT/'source_snapshot/materialize_twenty_expanded.py'),'exec'),namespace)
    namespace['materialize']()

def fit(workers):
    assert json.loads((OUT/'MATERIALIZATION_STATUS.json').read_text())['status']=='PASS'
    assert sha256(edger.RSCRIPT)==json.loads((ROOT/'scinfodesign/outputs/307_sle_monetary_cost_update/de/EDGE_R_EXECUTION_LOCK.json').read_text())['R_sha256']
    edger.launch(EXT,'designs',workers)
    for p in (EXT/'statistics').iterdir():
        target=DE/'statistics'/p.name
        if not target.exists():target.symlink_to(p.resolve())
    json_out(OUT/'EDGER_STATUS.json',dict(status='PASS',new_runs=30,reused_runs=31,original_R_source_unchanged=True))

def analyze():
    run.REPEATS=NREPS;run.PRIMARY=PRIMARY;run.evaluator=price.evaluator
    fast.verify_equivalence(OUT);fast.install();run.analyze(OUT)
    bio=pd.read_csv(OUT/'DONOR_BIOLOGY_SUMMARIES.csv',dtype={'donor_id':str})
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    rows=[]
    for (rep,ds),frame in bio.groupby(['repeat','dataset_id'],sort=False):
        frame=frame.sort_values('donor_id').reset_index(drop=True)
        np.testing.assert_array_equal(frame.donor_id,target.donor_id)
        for ep,(x,w,kind) in primary_biology_values(ds,{ds:frame}).items():
            for fit in (fast.meta_wls(x,w,target) if kind=='wls' else fast.correlation(x,w,target)):
                rows.append(dict(dataset_id=ds,repeat=rep,endpoint_id=ep,weighting='original_arm_specific',**fit))
    pd.DataFrame(rows).to_csv(OUT/'BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv',index=False)
    # Recomputed old point estimates must agree; retain the historical text
    # values for those repeats after this explicit numerical replay audit.
    replay=[]
    for name,keys,cols in [
        ('INFORMATION_AND_FIXED_SCORE_METRICS.csv',['dataset_id','repeat','mode'],['I_observed_plugin','observed_retention_vs_Full','fixed_pilot_score_AUC']),
        ('BIOLOGICAL_SENTINEL_EFFECTS.csv',['dataset_id','repeat','endpoint_id','weighting','stratum'],['estimate']),
        ('BIOLOGICAL_SENTINEL_EFFECTS_LEGACY_WEIGHTS.csv',['dataset_id','repeat','endpoint_id','stratum'],['estimate','se','p'])]:
        new=pd.read_csv(OUT/name);old=pd.read_csv(OLD/name);old=old[old.dataset_id.isin(new.dataset_id.unique())]
        cmp=new[new['repeat'].lt(10)].merge(old,on=keys,suffixes=('_new','_old'),validate='one_to_one')
        assert len(cmp)==len(old)
        for c in cols:np.testing.assert_allclose(cmp[c+'_new'],cmp[c+'_old'],rtol=1e-8,atol=1e-10,equal_nan=True)
        pd.concat([old,new[new['repeat'].ge(10)]],ignore_index=True).to_csv(OUT/name,index=False)
        replay.append(dict(file=name,first_ten_replay_rows=len(cmp),status='PASS'))
    json_out(OUT/'FIRST_TEN_POINT_REPLAY_AUDIT.json',replay)

def summarize():
    assert json.loads((OUT/'EDGER_STATUS.json').read_text())['status']=='PASS'
    ref=pd.read_csv(DE/'FULL_DISCOVERIES_LOCK.csv');assert len(ref)==502
    runs=pd.read_csv(EXT/'RUN_MANIFEST.csv');assert len(runs)==30
    ids=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv').dataset_id.tolist()
    oldrows=pd.read_csv(OLD/'DE_ASSOCIATIONS_ALL_TEN_REPEATS.csv')
    oldrows=oldrows[oldrows.dataset_id.isin(ids+[FULL])].copy()
    oldmetrics=pd.read_csv(OLD/'DE_METRICS_ALL_TEN_REPEATS.csv')
    oldmetrics=oldmetrics[oldmetrics.dataset_id.isin(ids+[FULL])].copy()
    frames=[oldrows];metrics=oldmetrics.to_dict('records');audit=[]
    for r in runs.itertuples():
        result=deplot.read_run(DE,r.run_id)
        for (ct,anc),f in result.groupby(['cell_type','ancestry']):
            np.testing.assert_allclose(false_discovery_control(f.PValue.to_numpy(),method='bh'),f.FDR,rtol=1e-8,atol=1e-12)
            np.testing.assert_array_equal(f.is_DE,f.status.eq('estimable')&f.FDR.lt(.05)&f.logFC.abs().gt(.5))
            audit.append(dict(run_id=r.run_id,cell_type=ct,ancestry=anc,n=len(f),status='PASS'))
        f=deplot.compare(ref,result);f['dataset_id']=r.dataset_id;f['repeat']=r.repeat;frames.append(f)
        metrics.append(dict(dataset_id=r.dataset_id,repeat=r.repeat,**deplot.metrics(f)))
        print('Audited new DE',r.run_id,flush=True)
    rows=pd.concat(frames,ignore_index=True);metrics=pd.DataFrame(metrics)
    assert len(metrics)==61 and len(rows)==61*502
    rows.to_csv(OUT/'DE_ASSOCIATIONS_ALL_TWENTY_REPEATS.csv',index=False)
    metrics.to_csv(OUT/'DE_METRICS_ALL_TWENTY_REPEATS.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'NEW_BH_AUDIT.csv',index=False)
    avg=metrics[metrics.dataset_id.ne(FULL)].groupby('dataset_id').agg(recovery_mean=('retention_fraction','mean'),
        recovery_SD=('retention_fraction','std'),recovery_min=('retention_fraction','min'),recovery_max=('retention_fraction','max'),
        n_repeats=('repeat','nunique'),effect_NRMSE_mean=('logFC_NRMSE_strict','mean'),
        direction_agreement_min=('same_direction_fraction_fixed_denominator','min')).reset_index()
    table=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv').merge(avg,on='dataset_id',validate='one_to_one')
    assert table.n_repeats.eq(NREPS).all();table.to_csv(OUT/'MAIN_DESIGN_RESULTS_TWENTY_REPEATS.csv',index=False)
    pivot=metrics[metrics.dataset_id.ne(FULL)].pivot(index='repeat',columns='dataset_id',values='retention_fraction')
    contrasts=[];long=[]
    for row in table[table.dataset_id.ne(PRIMARY)].itertuples():
        diff=(pivot[row.dataset_id]-pivot[PRIMARY])*100;se=float(diff.std(ddof=1)/np.sqrt(NREPS));half=float(t.ppf(.975,NREPS-1)*se)
        contrasts.append(dict(comparator_id=row.dataset_id,n_repeats=NREPS,mean_difference_pp=diff.mean(),
            SD_difference_pp=diff.std(ddof=1),Monte_Carlo_SE_pp=se,seed_only_MC_t_CI95_low_pp=diff.mean()-half,
            seed_only_MC_t_CI95_high_pp=diff.mean()+half,comparator_higher_repeats=int((diff>0).sum()),ties=int((diff==0).sum()),
            scope='Conditional sampling variability in this fixed cohort; not donor-population CI or equivalence'))
        long.extend(dict(repeat=int(rep),comparator_id=row.dataset_id,difference_pp=float(v)) for rep,v in diff.items())
    pd.DataFrame(contrasts).to_csv(OUT/'PAIRED_RECOVERY_CONTRASTS.csv',index=False)
    pd.DataFrame(long).to_csv(OUT/'PAIRED_RECOVERY_DIFFERENCES.csv',index=False)
    json_out(OUT/'DE_SUMMARY_AUDIT.json',dict(status='PASS',reference_associations=502,repeats=NREPS,
        reused_runs=31,new_runs=30,new_BH_families=len(audit),all_three_current_allocations_reported=True))
    print(table[['threshold_id','recovery_mean','recovery_SD']].to_string(index=False),flush=True)

def pipeline():
    stages=['lock','materialize']
    py=sys.executable;script=str(Path(__file__).resolve());env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for stage in stages:
        if stage=='lock':lock();continue
        with (OUT/'logs'/f'{stage}.log').open('x') as log:
            subprocess.run([py,'-u','-B',script,'--stage',stage],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    children=[]
    for stage in ['fit','analyze']:
        log=(OUT/'logs'/f'{stage}.log').open('x')
        child=subprocess.Popen([py,'-u','-B',script,'--stage',stage,'--workers','4'],stdout=log,stderr=subprocess.STDOUT,env=env)
        children.append((stage,child,log))
    for stage,child,log in children:
        code=child.wait();log.close()
        if code:raise RuntimeError(f'{stage} returned {code}; see logs')
    with (OUT/'logs/summarize.log').open('x') as log:
        subprocess.run([py,'-u','-B',script,'--stage','summarize'],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    json_out(OUT/'PIPELINE_COMPLETE.json',dict(status='PASS',repeats=NREPS,completed_at_utc=datetime.now(timezone.utc).isoformat()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['lock','materialize','fit','analyze','summarize','pipeline'],required=True)
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    {'lock':lock,'materialize':materialize,'fit':lambda:fit(a.workers),'analyze':analyze,'summarize':summarize,'pipeline':pipeline}[a.stage]()

if __name__=='__main__':main()
