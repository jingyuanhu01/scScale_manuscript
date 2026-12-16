"""Expand path templates into a new local working directory. No jobs are run."""
import argparse, ast, json, re
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('destination',type=Path)
root=parser.parse_args().destination.resolve()
if not re.fullmatch(r'/[A-Za-z0-9._/-]+',str(root)):
    parser.error('Use a plain POSIX path without spaces or shell metacharacters.')
src=Path(__file__).resolve().parent/'analysis'
if root.is_relative_to(src):parser.error('Choose an external working directory')
root.mkdir(parents=True,exist_ok=False)
for path in sorted(src.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts:continue
    dest=root/path.relative_to(src)
    text=path.read_text().replace('@ROOT@',str(root))
    if path.suffix=='.py':ast.parse(text)
    elif path.suffix=='.json':json.loads(text)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(text)
import hashlib
plan=root/'work/figure4_12800k_10k_20261211/PLAN.json'
digest=hashlib.sha256(plan.read_bytes()).hexdigest()
plan.with_suffix('.sha256').write_text(digest+chr(10))
(plan.parent/'MANIFEST.json').write_text(json.dumps(dict(plan_sha256=digest,chat_events=[]))+chr(10))
for file in (plan.parent/'chat').glob('*/*.json'):
    cfg=json.loads(file.read_text())
    cfg['plan_sha256']=hashlib.sha256(plan.read_bytes()).hexdigest()
    file.write_text(json.dumps(cfg,indent=2)+chr(10))
print('Source tree created at',root)
