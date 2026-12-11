#!/usr/bin/env python3
"""Fetch the pinned upstream software sources; checkpoint weights are separate."""
from pathlib import Path
import argparse,csv,os,subprocess
p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--method',default='all');a=p.parse_args()
rows=list(csv.DictReader((Path(__file__).parent/'source_revisions.tsv').open(),delimiter='\t'))
if a.method!='all':
 rows=[r for r in rows if r['method']==a.method]
 if not rows:p.error('Unknown source repository')
env=os.environ.copy();env['GIT_LFS_SKIP_SMUDGE']='1'
for r in rows:
 dest=a.workspace.resolve()/'singlecell_representation_models/sources'/r['method'];dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():subprocess.run(['git','clone','--no-checkout',r['url'],str(dest)],env=env,check=True)
 current=subprocess.run(['git','-C',str(dest),'rev-parse','HEAD'],capture_output=True,text=True)
 if current.stdout.strip()!=r['commit']:
  if subprocess.check_output(['git','-C',str(dest),'diff','HEAD','--name-only'],text=True).strip():raise RuntimeError(f'Uncommitted changes in {dest}; leaving them untouched.')
 subprocess.run(['git','-C',str(dest),'checkout','--detach',r['commit']],env=env,check=True)
 print(r['method'],r['commit'])
