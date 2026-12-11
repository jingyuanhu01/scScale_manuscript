"""Immutable inputs and receipts for the authorized SE-600M STATE comparison."""
import hashlib
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = CODE.parent
ROOT = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1')
PANEL = Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_pilot_20261022/expanded_20x20_20261025')
OLD = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_fixed_cell_budget_20261023_data/work')
PY = WORK/'tahoe_fixed_cell_budget_20261023/.venv/bin/python'
CPU = WORK/'geneformer_shared_chat_reuse/env/bin/python'
if sys.version_info[:2] == (3,12) and (ROOT/'runtime_overlay').exists():
    sys.path.insert(0,str(ROOT/'runtime_overlay'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8],'little')


def verify():
    p=json.loads((ROOT/'PROTOCOL.json').read_text())
    for name,digest in p['source_hashes'].items():assert sha(name)==digest,name
    for name,digest in p['metadata_hashes'].items():assert sha(name)==digest,name
    return p
