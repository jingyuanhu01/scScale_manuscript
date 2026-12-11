#!/usr/bin/env python3
"""02 — Original UMI, participant-mixture, and fixed-batch replicate generation."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from upstream_common import workspace,invoke,BENCH,COMBAT
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',choices=['dogma','combat','combat-fixed-batch'])
p.add_argument('--workspace',type=Path,required=True)
p.add_argument('--index',type=int,help='COMBAT view 0..109, or fixed-batch replicate 0..19')
p.add_argument('--write-design',action='store_true')
p.add_argument('--overwrite',action='store_true')
p.add_argument('--dry-run',action='store_true')
a=p.parse_args();root=workspace(a.workspace)
if a.dataset=='dogma':
    if a.index is not None or a.write_design:p.error('DOGMA generates its full 46-view bank in one run.')
    command=[sys.executable,root/BENCH/'scripts/01_generate_raw_count_matrices.py','--project',root,'--skip-v1-comparison']
else:
    if a.write_design==(a.index is not None):p.error('Choose --write-design or --index.')
    fixed=a.dataset=='combat-fixed-batch'
    if a.index is not None and not 0<=a.index<(20 if fixed else 110):p.error('Index outside the experiment design.')
    command=[sys.executable,root/COMBAT/('fixed_batch_curve_pipeline/01_generate_fixed_batch_matrices.py' if fixed else 'representation_pipeline/01_generate_sampling_matrices.py')]
    command+=['--write-design'] if a.write_design else ['--replicate-index' if fixed else '--manifest-index',a.index]
if a.overwrite:command+=['--overwrite']
invoke(command,root,a.dry_run)
