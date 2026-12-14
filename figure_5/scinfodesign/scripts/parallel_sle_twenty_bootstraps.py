#!/usr/bin/env python3
"""Execution-only acceleration: reuse verified bootstraps and parallelize new repeats.

The frozen bootstrap estimator, donor indices, inputs and replicate seeds are
unchanged. Each worker writes to an isolated directory. No repeats are dropped.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,inspect,json,os,shutil,subprocess,sys,textwrap,time
import numpy as np
import pandas as pd
import extend_sle_twenty_repeats as extension
import run_sle_threshold_retention as run
import run_sle_threshold_retention_fast as fast
import run_sle_monetary_update as price
from run_sle_four_arm_comparison import json_out
from run_sle_step9_one_time_validation import sha256

OUT=extension.OUT;OLD=extension.OLD;PRIMARY=extension.PRIMARY;FULL=extension.FULL
PAR=OUT/'parallel_bootstraps'
ASSIGNMENTS=[[10,13,16,19],[11,14,17],[12,15,18]]

def selected_old(rep,names):
    with np.load(OLD/f'PAIRED_DONOR_BOOTSTRAP_REPEAT_{rep}.npz') as z:
        idx=[z['datasets'].astype(str).tolist().index(n) for n in names]
        data={k:z[k].copy() for k in ['indices','modes','endpoints']}
        data.update(datasets=np.array(names))
        for key in ['I','AUC','sentinel_effects','NRMSE']:data[key]=z[key][:,idx].copy()
    return data

def ready_reference():
    assert json.loads((OUT/'MATERIALIZATION_STATUS.json').read_text())['status']=='PASS'
    assert not (OUT/'ANALYSIS_STATUS.json').exists()
    names=np.load(OUT/'FACTOR_CHECKPOINT.npz')['datasets'].astype(str).tolist()
    path=OUT/'PAIRED_DONOR_BOOTSTRAP_REPEAT_0.npz'
    assert path.exists(),'Let the unchanged serial run complete repeat zero first'
    expected=selected_old(0,names);errors={}
    with np.load(path) as z:
        np.testing.assert_array_equal(z['indices'],expected['indices'])
        for key in ['I','AUC','sentinel_effects','NRMSE']:
            np.testing.assert_allclose(z[key],expected[key],atol=1e-9,rtol=1e-8,equal_nan=True)
            errors[key]=float(np.nanmax(np.abs(z[key]-expected[key])))
    return names,errors

def worker(index):
    dest=PAR/f'worker_{index}';dest.mkdir(exist_ok=False)
    for name in ['PROTOCOL_LOCK.json','PLANNING_LOCK_CHECKSUMS.json','EXECUTION_LOCK.json','COST_MODEL_LOCK.json',
        'TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','EVALUATION_UNIVERSE_LOCK.csv','TWENTY_REPEAT_EXTENSION_LOCK.json',
        'GENE_CHECKPOINT.npz','FACTOR_CHECKPOINT.npz','DONOR_BIOLOGY_SUMMARIES.csv','DATASET_REALIZATION_BY_DONOR.csv']:
        (dest/name).symlink_to((OUT/name).resolve())
    (dest/'source_snapshot').mkdir()
    run.REPEATS=20;run.PRIMARY=PRIMARY;run.evaluator=price.evaluator;fast.install()
    source=inspect.getsource(run.analyze)
    original='for r in range(REPEATS):\n        log(f"Paired donor bootstrap for cell/thinning repeat {r+1}/{REPEATS}")'
    assert source.count(original)==1
    source=source.replace(original,'for r in ASSIGNED_REPEATS:\n        log(f"Paired donor bootstrap for cell/thinning repeat {r+1}/{REPEATS}")')
    (dest/'source_snapshot/bootstrap_subset_expanded.py').write_text(source)
    namespace=dict(vars(run));namespace['ASSIGNED_REPEATS']=ASSIGNMENTS[index]
    exec(compile(source,str(dest/'source_snapshot/bootstrap_subset_expanded.py'),'exec'),namespace)
    namespace['analyze'](dest)
    json_out(dest/'WORKER_COMPLETE.json',dict(status='PASS',assigned_repeats=ASSIGNMENTS[index],
        bootstrap_draws_per_repeat=1000,statistical_code_unchanged=True))

def merge_intervals(names):
    info=pd.read_csv(OUT/'INFORMATION_AND_FIXED_SCORE_METRICS.csv')
    points=pd.read_csv(OUT/'BIOLOGICAL_SENTINEL_EFFECTS.csv')
    points=points[points.weighting.eq('fixed_Full_donor_weights')&points.stratum.isin(['meta_IVW','meta_FisherZ'])]
    lookup=points.set_index(['repeat','dataset_id','endpoint_id']).estimate
    sentinel=np.array([[[lookup.loc[(r,d,e)] for e in run.ENDPOINTS] for d in names] for r in range(20)])
    i_infty=info.groupby('mode').I_infinity_frozen.first().to_dict()
    # Reuse the original interval-construction block verbatim. The reference
    # column is the current RMT allocation, as in the serial twenty-repeat run.
    source=inspect.getsource(run.analyze)
    begin=source.index('        for a,d in enumerate(datasets):\n            n,lo,hi=interval(bnrmse[:,a])')
    end=source.index('    pd.DataFrame(info_intervals).to_csv',begin)
    block=textwrap.dedent(source[begin:end]);(PAR/'interval_summary_original_block.py').write_text(block)
    ns=dict(vars(run));ns.update(datasets=names,dfull=names.index(FULL),dprimary=names.index(PRIMARY),
        i_infty=i_infty,sentinel=sentinel,info_intervals=[],sentinel_intervals=[],gene_intervals=[])
    for r in range(20):
        with np.load(OUT/f'PAIRED_DONOR_BOOTSTRAP_REPEAT_{r}.npz') as z:
            np.testing.assert_array_equal(z['datasets'].astype(str),names)
            ns.update(r=r,bmi=z['I'],bauc=z['AUC'],bsent=z['sentinel_effects'],bnrmse=z['NRMSE'])
            exec(compile(block,str(PAR/'interval_summary_original_block.py'),'exec'),ns)
    for name,key in [('INFORMATION_PAIRED_INTERVALS.csv','info_intervals'),
        ('BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv','sentinel_intervals'),('DISEASE_EFFECT_PAIRED_INTERVALS.csv','gene_intervals')]:
        pd.DataFrame(ns[key]).to_csv(OUT/name,index=False)
    # Complete the existing, unchanged point-summary/replay code after its
    # serial bootstrap call, without repeating that call.
    src=inspect.getsource(extension.analyze)
    rest=src.split('fast.verify_equivalence(OUT);fast.install();run.analyze(OUT)\n',1)[1]
    code='def finish_points():\n'+rest
    run.REPEATS=20;run.PRIMARY=PRIMARY;fast.install()
    scope=dict(vars(extension));exec(compile(code,str(PAR/'finish_existing_point_summary'),'exec'),scope)
    scope['finish_points']()
    json_out(OUT/'ANALYSIS_STATUS.json',dict(status='COMPLETE_EXPLORATORY_RETENTION_ANALYSIS',cell_repeats=20,
        paired_donor_bootstraps_per_repeat=1000,historical_information_replay=True,
        no_formal_noninferiority_or_all_information_retained_claim=True,
        first_ten_bootstrap_arrays_exactly_reused_after_current_repeat_zero_equivalence=True,
        independent_new_repeats_parallelized=True))

def resume():
    names,errors=ready_reference()
    PAR.mkdir(exist_ok=False)
    json_out(PAR/'EXECUTION_ONLY_AMENDMENT.json',dict(at_utc=datetime.now(timezone.utc).isoformat(),
        reason='Avoid recomputing already verified old bootstrap draws; parallelize independent new repeat loops',
        serial_repeat_zero_compared_with_old_1000_draws=True,maximum_absolute_replay_errors=errors,
        original_first_ten_factor_and_gene_arrays_reused=True,bootstrap_assignments=ASSIGNMENTS,
        model_prices_designs_QC_seeds_estimators_and_inference_rules_changed=False,
        original_statistical_source_sha256=sha256(Path(run.__file__)),fast_source_sha256=sha256(Path(fast.__file__)),
        original_analysis_log_retained=True,edgeR_fits_continue_unchanged=True,source_sha256=sha256(Path(__file__))))
    # Stop only our redundant serial analysis and its waiting supervisors;
    # the independent original edgeR runner is deliberately left running.
    for pid,signature in [(83996,b'PIPELINE_COMPLETE.json'),(84745,b'--stage\x00analyze'),(83754,b'--stage\x00pipeline')]:
        try:
            command=Path(f'/proc/{pid}/cmdline').read_bytes()
            assert signature in command,(pid,command)
            os.kill(pid,15)
        except (ProcessLookupError,FileNotFoundError):pass
    for _ in range(30):
        stat=Path('/proc/84745/stat')
        if not stat.exists() or stat.read_text().split()[2]=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('Serial analysis did not stop; do not touch its active checkpoint files')
    archive=PAR/'serial_completed_references';archive.mkdir()
    for p in OUT.glob('PAIRED_DONOR_BOOTSTRAP_REPEAT_*.npz'):shutil.move(str(p),archive/p.name)
    for r in range(10):np.savez_compressed(OUT/f'PAIRED_DONOR_BOOTSTRAP_REPEAT_{r}.npz',**selected_old(r,names))
    children=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for index in range(3):
        log=(PAR/f'worker_{index}.log').open('x')
        p=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',str(index)],stdout=log,stderr=subprocess.STDOUT,env=env)
        children.append((index,p,log))
    for index,child,log in children:
        result=child.wait();log.close();assert result==0,(index,result)
        dest=PAR/f'worker_{index}'
        assert json.loads((dest/'WORKER_COMPLETE.json').read_text())['status']=='PASS'
        # Isolated workers independently reproduce all twenty point estimates.
        for filename,keys,columns in [('INFORMATION_AND_FIXED_SCORE_METRICS.csv',['dataset_id','repeat','mode'],['I_observed_plugin']),
            ('BIOLOGICAL_SENTINEL_EFFECTS.csv',['dataset_id','repeat','endpoint_id','weighting','stratum'],['estimate'])]:
            parent=pd.read_csv(OUT/filename);current=pd.read_csv(dest/filename)
            c=parent.merge(current,on=keys,suffixes=('_parent','_worker'),validate='one_to_one')
            assert len(c)==len(parent)==len(current)
            for k in columns:np.testing.assert_allclose(c[k+'_parent'],c[k+'_worker'],atol=1e-10,rtol=1e-8,equal_nan=True)
        for r in ASSIGNMENTS[index]:
            target=OUT/f'PAIRED_DONOR_BOOTSTRAP_REPEAT_{r}.npz';assert not target.exists()
            shutil.copy2(dest/target.name,target)
    merge_intervals(names)
    # Wait for the original, unmodified edgeR workers to complete their fits.
    while not (OUT/'EDGER_STATUS.json').exists():
        stat=Path('/proc/84744/stat')
        if not stat.exists() or stat.read_text().split()[2]=='Z':raise RuntimeError('Original edgeR runner ended without PASS')
        time.sleep(20)
    assert json.loads((OUT/'EDGER_STATUS.json').read_text())['status']=='PASS'
    with (OUT/'logs/summarize.log').open('x') as log:
        subprocess.run([sys.executable,'-u','-B',str(Path(extension.__file__).resolve()),'--stage','summarize'],
            stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    json_out(OUT/'PIPELINE_COMPLETE.json',dict(status='PASS',repeats=20,completed_at_utc=datetime.now(timezone.utc).isoformat(),
        execution_only_amendment=str(PAR/'EXECUTION_ONLY_AMENDMENT.json')))
    final=Path(__file__).with_name('finalize_sle_twenty_repeats_usd.py')
    with Path('/tmp/sle_20_repeat_finalize.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-B',str(final)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    print('PASS all twenty repeats, unchanged statistics, and publication export',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,choices=range(3));a=p.parse_args()
    if a.worker is None:resume()
    else:worker(a.worker)

if __name__=='__main__':main()
