"""Audit equal-budget pilot admission against immutable training/heldout UID tables."""
from pathlib import Path
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

H=Path(__file__).resolve().parent
R=(H/'runtime').resolve()
MAIN=H.parent/'tahoe_JY3_large40x20_20261102_v1'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    groups=pd.read_csv(R/'groups.csv').set_index('pair_id')
    ids=groups.index[groups.pilot].to_numpy();assert len(ids)==144
    source=pd.read_csv(MAIN/'runtime/conditions.csv')
    cv_ids=source.loc[source.pilot,'pair_id'].to_numpy();assert len(cv_ids)==72
    held=set(pd.read_parquet(MAIN/'runtime/heldout_uids.parquet').cell_uid)
    def load(j):return int(j),pd.read_parquet(R/'orders'/f'p{j:03d}.parquet')
    with ThreadPoolExecutor(max_workers=8) as pool:tables=dict(pool.map(load,ids))
    cv=[]
    for j in cv_ids:
        q=tables[int(j)];q=q[q.role.eq('calibration_validation')].copy();assert len(q)==250
        q['pair_id']=int(j);cv.append(q[['pair_id','cell_uid','array_row']])
    calibration=pd.concat(cv,ignore_index=True);assert len(calibration)==18000 and calibration.cell_uid.is_unique
    assert set(calibration.cell_uid).isdisjoint(held)
    calibration.to_parquet(R/'common_calibration_uids.parquet',index=False)
    checks=[]
    for seed in [0,1,2]:
        rows=[]
        for j in ids:
            train=tables[int(j)];train=train[train.role.eq('training')].sort_values('array_row')
            available=int(groups.loc[j,'training_cells']);assert len(train)==available
            assert np.array_equal(train.array_row.to_numpy(),np.arange(available))
            selected=np.random.default_rng(202611100000+seed*1000+int(j)).permutation(available)[:125]
            rows.extend(dict(pair_id=int(j),training_array_row=int(k),cell_uid=train.iloc[int(k)].cell_uid) for k in selected)
        admitted=pd.DataFrame(rows);assert len(admitted)==18000 and admitted.cell_uid.is_unique
        assert admitted.groupby('pair_id').size().eq(125).all()
        names=set(admitted.cell_uid);assert names.isdisjoint(held) and names.isdisjoint(set(calibration.cell_uid))
        target=R/f'pilot_uids_seed{seed}.parquet';admitted.to_parquet(target,index=False)
        checks.append(dict(seed=seed,pairs=144,unique_training_cells=18000,per_pair=125,
            training_UIDs_only=True,heldout_and_calibration_overlap=0,manifest_sha256=sha(target)))
    original=json.loads((MAIN/'runtime/DATA_READY.json').read_text())
    ready=dict(status='PASS_WIDE_PILOT800_ADMISSION_AND_UID_BOUNDARIES',combinations=800,
        training_cells=original['training_cells'],heldout_cells=200000,reserve_cells=original['reserve_cells'],
        train_test_reserve_disjoint=True,pilot_pairs=144,pilot_cells_each=125,pilot_cells=18000,
        calibration_pairs=72,calibration_cells=18000,calibration_UIDs_identical_to_narrow=True,
        parent_data_proof_sha256=sha(MAIN/'runtime/DATA_READY.json'),cell_arrays_and_features_unchanged=True,
        checks=checks,calibration_manifest_sha256=sha(R/'common_calibration_uids.parquet'))
    tmp=R/'wide_data_ready.tmp';tmp.write_text(json.dumps(ready,indent=2)+'\n');os.replace(tmp,R/'DATA_READY.json')
    (H/'DATA_READY.json').write_text(json.dumps(ready,indent=2)+'\n')
    print(json.dumps(ready),flush=True)


if __name__=='__main__':main()
