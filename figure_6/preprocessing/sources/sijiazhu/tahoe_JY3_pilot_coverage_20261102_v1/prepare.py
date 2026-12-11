"""Prepare a predeclared single-seed pilot-coverage follow-up; never submit GPUs."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent
PARENT=H.parent/'tahoe_JY3_large40x20_20261102_v1'
R=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_pilot_coverage_20261102_v1')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    plan=json.loads((H/'PLAN.json').read_text())
    R.mkdir(exist_ok=True,parents=True)
    for name in ['logs','runs','pilots','numba']:(R/name).mkdir(exist_ok=True)
    if not (H/'runtime').exists():(H/'runtime').symlink_to(R,target_is_directory=True)
    assert (H/'runtime').resolve()==R
    for name in ['normalized','orders','chemical.npy','controls_SE.npy','controls_expression.npy','test.npy','reference.npz','DATA_READY.json']:
        target=R/name
        if not target.exists():target.symlink_to((PARENT/'runtime'/name).resolve())
    for name in ['conditions.csv','groups.csv']:
        t=pd.read_csv(PARENT/'runtime'/name)
        t['pilot']=t.pair_id.isin(plan['pilot_pair_ids']);assert t.pilot.sum()==144
        t.to_csv(R/name,index=False)
    # Numerical engine, metrics, and state serialization are exact parent copies.
    for name in ['utils.py','engine.py','async_evaluation.py']:
        shutil.copy2(PARENT/name,H/name)
    worker=(PARENT/'worker.py').read_text()
    edits={
      "LIVE=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_random_calibration_20261030_v2/08_benchmark_count_distance_indicator')":"LIVE=R",
      'cnt=np.where(d.pilot,250,0)':'cnt=np.where(d.pilot,125,0)',
      'assert len(curves)==41 and len(ledger)==200':'assert len(curves)==21 and len(ledger)==100',
      "status='COMPLETE_NESTED800_50K'":"status='COMPLETE_WIDE_PILOT800_25K'",
      'steps=200,':'steps=100,',
      'added_cells=50000,evaluations=41,optimizer_updates=22000':'added_cells=25000,evaluations=21,optimizer_updates=11000',
    }
    for old,new in edits.items():
        assert worker.count(old)==1,(old,worker.count(old));worker=worker.replace(old,new)
    (H/'worker.py').write_text(worker)
    for name in ['GPU_PREFLIGHT_VERIFIED.json','ASYNC_EVALUATION_VERIFIED.json','AUTHORIZATION_SCOPE.json']:
        shutil.copy2(PARENT/name,H/name)
    parent=json.loads((PARENT/'PROTOCOL.json').read_text())
    p=dict(method_id=plan['method_id'],stage='PREPARED_OPTIONAL_NOT_SUBMITTED',
        methods=['information','random'],seeds=[0,1,2],tasks=[dict(seed=s,method=m) for s in [0,1,2] for m in ['information','random']],
        steps=100,added_cells=25000,pilot_cells=18000,pilot_pairs=144,pilot_cells_each=125,
        cumulative_GPU_cap_hours=280,maximum_extra_GPU_hours=2.25,
        scientific_cycle=parent['scientific_cycle'],total_combinations=800,
        validation=plan['validation'],pilot_training=plan['pilot_training'],
        pilot_sha256={},pilot_dependency='Only execute trajectories after new common pilot converges and checksum is recorded',
        engine_sha256=sha(H/'engine.py'),parent_protocol_sha256=sha(PARENT/'PROTOCOL.json'),
        inherited_numeric_proofs='Exact same engine/metrics/checkpoint arithmetic; changed experimental factor is pilot coverage/depth at equal18000cells',
        code_sha256={name:sha(H/name) for name in ['utils.py','engine.py','async_evaluation.py','worker.py','pilot.py','entry.py','pilot_entry.py','source_pilot_policy.py']},
        parent_outcomes_not_used_to_change_plan=True)
    (H/'PROTOCOL_PREPARED.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
    print('Optional pilot coverage prepared; no GPU submitted',flush=True)


if __name__=='__main__':main()
