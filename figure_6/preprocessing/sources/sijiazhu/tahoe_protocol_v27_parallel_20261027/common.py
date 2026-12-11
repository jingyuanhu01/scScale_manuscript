"""The user-approved 60 GPU-hour run; scientific configuration remains unchanged."""
import hashlib
import json
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
WORK = CODE.parent
ROOT = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_protocol_v27_parallel_20261027_v1')
PREFLIGHT = ROOT.parent / 'tahoe_protocol_v27_preflight_20261027'
REVIEW = WORK / 'tahoe_protocol_v27_review_20261027'
SOURCE = Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026')
DATASET = Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def seed(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], 'little')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def verify():
    p = json.loads((ROOT / 'PROTOCOL.json').read_text())
    assert p['authorization']['maximum_actual_GPU_hours'] == 60
    for group in ['source_hashes', 'input_hashes']:
        for path, digest in p[group].items():
            assert sha(path) == digest, path
    for i in [0, 1]:
        probe = json.loads((PREFLIGHT / f'probes/probe{i}/COMPLETE.json').read_text())
        assert probe['status'] == 'PASS_BOUNDED_NATIVE_SE_ST_AND_TIMING_PROBE'
    return p
