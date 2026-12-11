from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = (H/'runtime').resolve()/'expansion20x20'
def run(i):
    with (ROOT/'logs'/f'chunk_{i:02d}.log').open('a') as log:
        result = subprocess.run([sys.executable, '-u', str(H/'extract_expansion.py'),str(i)], stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps(dict(chunk=i, returncode=result.returncode)), flush=True)
    return result.returncode

with ThreadPoolExecutor(max_workers=16) as pool:
    results=list(pool.map(run,range(16)))
if any(results):
    (ROOT/'EXTRACTION_FAILED.json').write_text(json.dumps(dict(job_id=os.environ.get('SLURM_JOB_ID'),returncodes=results),indent=2)+'\n')
    raise SystemExit(1)
subprocess.run([sys.executable,'-u',str(H/'build_expansion.py')],check=True)
