#!/usr/bin/env python3
"""Run Full first, freeze reference/display rows, then run all shallow designs."""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_sle_edger_retention import OUT, ROOT, SOURCE, MODULES, dump
from run_sle_step9_one_time_validation import CELL_TYPES_S3, sha256

RSCRIPT=ROOT/'scripts/fit_sle_edger_retention.R'

def launch(out,stage,workers):
    def job(ct):
        logpath=out/'logs'/f'edgeR_{stage}_{ct}.log'
        with logpath.open('x') as log:
            env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
            result=subprocess.run(['Rscript','--vanilla',str(RSCRIPT),str(out),stage,ct],stdout=log,stderr=subprocess.STDOUT,env=env)
        if result.returncode:
            raise RuntimeError(f'{stage} {ct} failed; see {logpath}')
        print(f'PASS edgeR {stage}: {ct}',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(job,ct) for ct in CELL_TYPES_S3]
        for f in concurrent.futures.as_completed(futures): f.result()

def freeze_reference(out):
    old=json.loads((SOURCE/'PROTOCOL_LOCK.json').read_text())
    entries=pd.read_csv(out/'EVALUATION_UNIVERSE_LOCK.csv').drop(columns=['full_effect','full_p','full_FDR','in_primary_panel'])
    entries['module']=entries['module'].fillna('Unassigned')
    mapping=pd.read_csv(old['source_paths']['old_mapping'])
    entries=entries.merge(mapping[['gene','raw_index','raw_ensembl_id','available_in_public_raw_counts']],on='gene',validate='many_to_one')
    full=pd.concat([pd.read_csv(out/'statistics'/f'full__{ct}__{anc}.csv.gz') for ct in CELL_TYPES_S3 for anc in ['Asian','European']],ignore_index=True)
    full['is_DE']=full.is_DE.astype(bool)
    ref=entries.merge(full,on=['raw_index','cell_type','ancestry'],how='left',validate='many_to_one')
    ref['full_status']=ref.status.fillna('not_in_Full_tested_family_or_unmapped')
    ref['full_is_DE']=ref.is_DE.fillna(False).astype(bool)
    ref['paper_direction_agrees']=np.sign(ref.logFC)==np.sign(ref.original_paper_logFC)
    ref.to_csv(out/'ORIGINAL_PANEL_FULL_SCREEN.csv',index=False)
    reference=ref[ref.full_is_DE].copy()
    assert len(reference)>0 and not reference.duplicated(['gene','cell_type','ancestry']).any()
    reference['module_rank']=reference.module.map({m:i for i,m in enumerate(MODULES)})
    reference=reference.sort_values(['module_rank','gene','cell_type','ancestry']).reset_index(drop=True)
    reference['reference_id']=np.arange(len(reference))
    reference.to_csv(out/'FULL_DISCOVERIES_LOCK.csv',index=False)
    full[full.is_DE].to_csv(out/'FULL_ALL_GENOME_DISCOVERIES.csv.gz',index=False,compression='gzip')
    display=[]
    for module in MODULES:
        group=reference[reference.module.eq(module)].copy()
        if not len(group): continue
        group['abs_logFC']=group.logFC.abs()
        group=group.sort_values(['abs_logFC','gene','cell_type','ancestry']).reset_index(drop=True)
        n=min(4,len(group)); pos=np.floor((np.arange(n)+.5)*len(group)/n).astype(int)
        display.append(group.iloc[pos])
    panel=pd.concat(display,ignore_index=True)
    panel['display_row']=np.arange(len(panel))
    panel.to_csv(out/'DISPLAY_ROWS_LOCK.csv',index=False)
    lock={'locked_at_utc':datetime.now(timezone.utc).isoformat(),
          'all_downsample_statistics_absent':not any(p.name.startswith(('d0_','d1_','d2_','d3_','d4_')) for p in (out/'statistics').glob('*.csv.gz')),
          'reference_n':len(reference),'display_n':len(panel),'paper_direction_agree_n':int(reference.paper_direction_agrees.sum()),
          'main_repeat':0,'files':{n:sha256(out/n) for n in ['FULL_DISCOVERIES_LOCK.csv','DISPLAY_ROWS_LOCK.csv','ORIGINAL_PANEL_FULL_SCREEN.csv','FULL_ALL_GENOME_DISCOVERIES.csv.gz']}}
    assert lock['all_downsample_statistics_absent']
    dump(out/'REFERENCE_AND_DISPLAY_LOCK.json',lock)
    print('LOCKED Full reference and display rows before any low-design fits:',len(reference),len(panel),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['full','designs'],required=True)
    p.add_argument('--outdir',type=Path,default=OUT);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    assert json.loads((a.outdir/'MATERIALIZATION_STATUS.json').read_text())['status']=='PASS'
    lockpath=a.outdir/'EDGE_R_EXECUTION_LOCK.json'
    if a.stage=='full':
        if lockpath.exists(): raise FileExistsError('Full execution already started')
        payload={'date_utc':datetime.now(timezone.utc).isoformat(),'R_source':str(RSCRIPT),'R_sha256':sha256(RSCRIPT),
                 'runner_sha256':sha256(Path(__file__)),'R':'4.3.3','edgeR':'4.0.16','glmQLFit_legacy':True,
                 'source_note':'Explicit reproducible pipeline inspired by original methods; original upstream edgeR code not available.',
                 'workers':a.workers}
        dump(lockpath,payload)
        shutil.copy2(RSCRIPT,a.outdir/'source_snapshot'/RSCRIPT.name)
        shutil.copy2(Path(__file__),a.outdir/'source_snapshot'/Path(__file__).name)
        launch(a.outdir,'full',a.workers)
        freeze_reference(a.outdir)
    else:
        lock=json.loads(lockpath.read_text())
        assert sha256(RSCRIPT)==lock['R_sha256'] and sha256(Path(__file__))==lock['runner_sha256']
        ref=json.loads((a.outdir/'REFERENCE_AND_DISPLAY_LOCK.json').read_text())
        for n,d in ref['files'].items(): assert sha256(a.outdir/n)==d
        launch(a.outdir,'designs',a.workers)
    dump(a.outdir/f'EDGER_{a.stage.upper()}_STATUS.json',{'status':'PASS','date_utc':datetime.now(timezone.utc).isoformat()})

if __name__=='__main__': main()
