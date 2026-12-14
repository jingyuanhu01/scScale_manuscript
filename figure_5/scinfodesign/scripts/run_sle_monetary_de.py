#!/usr/bin/env python3
"""Original all-gene edgeR pipeline for cost-update realizations.

Changes are routing and disk-backed workspace only. The Full reference and
tested gene families are reused byte-for-byte; all statistical choices frozen.
"""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import pandas as pd
import prepare_sle_edger_retention as prep
import run_sle_edger_retention as edger
from run_sle_four_arm_comparison import json_out
from run_sle_step9_one_time_validation import sha256
from run_sle_monetary_update import OUT,DE_OLD

DE=OUT/'de'
WORK=Path('/mnt/scinfodesign/sle_cost_update_307')

def lock(out):
    if (out/'DE_PROTOCOL_LOCK.json').exists():raise FileExistsError('Preserve prior DE execution')
    old=json.loads((OUT/'PROTOCOL_LOCK.json').read_text())
    WORK.mkdir(parents=True,exist_ok=True)
    (WORK/'counts').mkdir(exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    for sub in ['source_snapshot','statistics','figures','logs']:(out/sub).mkdir(exist_ok=True)
    (out/'counts').symlink_to(WORK/'counts',target_is_directory=True)
    (out/'environment').symlink_to(DE_OLD/'environment',target_is_directory=True)
    shutil.copytree(OUT/'qc',out/'qc')
    for n in ['TARGET_DONORS.csv','THRESHOLD_DESIGNS.csv','EVALUATION_UNIVERSE_LOCK.csv']:
        shutil.copy2(OUT/n,out/n)
    # Reference and filter families predate the new designs and are not reselected.
    names=['FULL_DISCOVERIES_LOCK.csv','DISPLAY_ROWS_LOCK.csv','ORIGINAL_PANEL_FULL_SCREEN.csv',
           'FULL_ALL_GENOME_DISCOVERIES.csv.gz','REFERENCE_AND_DISPLAY_LOCK.json']
    for n in names:shutil.copy2(DE_OLD/n,out/n)
    for pattern in ['full__*.csv.gz','family__*.csv']:
        for p in (DE_OLD/'statistics').glob(pattern):shutil.copy2(p,out/'statistics'/p.name)
    ref=json.loads((out/'REFERENCE_AND_DISPLAY_LOCK.json').read_text())
    for n,d in ref['files'].items():assert sha256(out/n)==d
    protocol=json.loads((DE_OLD/'DE_PROTOCOL_LOCK.json').read_text())
    protocol.update(classification='New literature-cost retrospective design evaluation; same frozen SLE information model and DE methods',
        original_Optimal_unchanged=True,sampling='All new canonical cost/threshold/baseline/sensitivity designs, three repeats; historical seeds preserved.',
        frozen_Full_reference_reused=str(DE_OLD),source_price_lock=str(OUT/'COST_MODEL_LOCK.json'),
        reference_n=502,source_sha256={n:sha256(DE_OLD/n) for n in names},
        raw_expected_sha256=old['h5ad_expected_sha256'])
    json_out(out/'DE_PROTOCOL_LOCK.json',protocol)
    for p in [Path(__file__),Path(prep.__file__),Path(edger.RSCRIPT)]:shutil.copy2(p,out/'source_snapshot'/p.name)
    json_out(out/'SELF_TEST.json',prep.self_test())
    return old

def materialize():
    prep.SOURCE=OUT
    prep.lock=lock
    zeros=np.zeros
    # Observe, but never redraw, the exact per-cell library totals used by the
    # original thinning routine. This supplies TRUE pooled UMI medians.
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id')
    designs=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv').drop_duplicates('dataset_id')
    order=[(str(d),rep,str(arm)) for d in target.donor_id for rep in range(3) for arm in designs.dataset_id]
    thin_original=prep.thin_union
    call_index=0
    histograms={}
    def observe_thin(*args,**kwargs):
        nonlocal call_index
        result=thin_original(*args,**kwargs)
        donor,rep,arm=order[call_index];call_index+=1
        vals=np.asarray(result[1],dtype=np.int64)
        add=np.bincount(vals)
        key=(arm,rep)
        previous=histograms.get(key,np.zeros(1,dtype=np.int64))
        if len(previous)<len(add):previous=np.pad(previous,(0,len(add)-len(previous)))
        previous[:len(add)]+=add;histograms[key]=previous
        return result
    def disk_zeros(shape,*args,**kwargs):
        if isinstance(shape,tuple) and len(shape)==4 and np.prod(shape)>100_000_000:
            dtype=kwargs.get('dtype',args[0] if args else float)
            path=WORK/'pseudobulk_workspace.int32'
            if path.exists():raise FileExistsError('Refuse to replace active pseudobulk workspace')
            print('Using disk-backed pseudobulk workspace:',shape,str(path),flush=True)
            return np.memmap(path,dtype=dtype,mode='w+',shape=shape)
        return zeros(shape,*args,**kwargs)
    np.zeros=disk_zeros
    prep.thin_union=observe_thin
    try:prep.materialize(DE)
    finally:np.zeros=zeros;prep.thin_union=thin_original
    assert call_index==len(order)
    records=[]
    for (arm,rep),hist in histograms.items():
        n=int(hist.sum());cumulative=np.cumsum(hist)
        def at(k):return int(np.searchsorted(cumulative,k+1))
        median=(at((n-1)//2)+at(n//2))/2
        total=int(hist@np.arange(len(hist),dtype=np.int64))
        records.append(dict(dataset_id=arm,repeat=rep,cells=n,total_UMI=total,
                            mean_UMI=total/n,pooled_cell_median_UMI=median))
    pd.DataFrame(records).to_csv(OUT/'POOLED_CELL_UMI_METRICS.csv',index=False)
    json_out(DE/'POOLED_UMI_AUDIT.json',dict(status='PASS',
        exact_thinning_outputs_observed_not_resampled=True,thinning_calls=call_index,
        original_random_streams_unchanged=True))

def fit(workers):
    assert json.loads((DE/'MATERIALIZATION_STATUS.json').read_text())['status']=='PASS'
    previous=json.loads((DE_OLD/'EDGE_R_EXECUTION_LOCK.json').read_text())
    assert sha256(edger.RSCRIPT)==previous['R_sha256'], 'Frozen DE model source changed'
    shutil.copy2(Path(__file__),DE/'source_snapshot'/Path(__file__).name)
    json_out(DE/'EDGE_R_EXECUTION_LOCK.json',dict(R_source=str(edger.RSCRIPT),R_sha256=sha256(edger.RSCRIPT),
        R='4.3.3',edgeR='4.0.16',frozen_Full_reference_reused=True,workers=workers))
    edger.launch(DE,'designs',workers)
    json_out(DE/'EDGER_DESIGNS_STATUS.json',dict(status='PASS',full_reference_reused=True))

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['materialize','fit'],required=True)
    p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    materialize() if a.stage=='materialize' else fit(a.workers)

if __name__=='__main__':main()
