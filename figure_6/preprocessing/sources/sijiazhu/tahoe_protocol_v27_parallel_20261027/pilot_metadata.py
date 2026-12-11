"""Full paid-pilot UID manifest; never reads evaluation or acquisition RNA."""
import json
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from common import ROOT, SOURCE, DATASET, save, sha, seed


def main():
    start = time.monotonic()
    out = ROOT / 'plan/PILOT_UIDS.parquet'
    if (ROOT / 'PILOT_METADATA_READY.json').exists():
        receipt = json.loads((ROOT / 'PILOT_METADATA_READY.json').read_text())
        assert sha(out) == receipt['UID_sha256']
        return
    assert not out.exists(), 'Incomplete manifest must be inspected before regeneration'
    conditions = pd.read_csv(SOURCE / 'protocol_state_benchmark/state_panel_v4/conditions.csv')
    pilot = conditions[conditions.state_role == 'pilot'].sort_values(['cell_name', 'drug']).copy()
    assert len(pilot) == 860 and pilot.training_available.sum() == 1998239
    assert pilot.plate.eq('plate6').all()
    control = pd.read_csv(SOURCE / 'groups.csv')
    control = control[(control.kind == 'control') & (control.plate == 'plate6') & control.cell_name.isin(pilot.cell_name.unique())].copy()
    assert len(control) == 10
    control['state_role'] = 'control'
    groups = pd.concat([pilot, control], ignore_index=True)
    lookup = pd.read_csv(SOURCE / 'sample_lookup.csv')
    lookup = lookup[lookup.group_id.isin(groups.group_id)]
    keys = ['plate', 'sample', 'BARCODE_SUB_LIB_ID', 'cell_line']
    cols = ['plate', 'sample', 'cell_name', 'cell_line', 'BARCODE_SUB_LIB_ID', 'tscp_count']
    filt = (ds.field('plate') == 'plate6') & (ds.field('pass_filter') == 'full') & ds.field('sample').isin(lookup['sample'].unique().tolist()) & ds.field('cell_name').isin(pilot.cell_name.unique().tolist())
    print('PILOT_METADATA_READ', flush=True)
    m = ds.dataset(str(DATASET / 'metadata/obs_metadata.parquet')).to_table(columns=cols, filter=filt).to_pandas()
    for k in cols:
        if k != 'tscp_count':
            m[k] = m[k].astype(str)
    m = m.merge(lookup[['plate', 'sample', 'cell_name', 'cell_line', 'group_id']], validate='many_to_one')
    m['cell_hash'] = pd.util.hash_pandas_object(m[keys], index=False).to_numpy(np.uint64)
    m['cell_uid'] = m[keys].agg('|'.join, axis=1)
    assert m.cell_uid.is_unique and m.cell_hash.is_unique
    bank = ds.dataset(str(SOURCE / 'bank/selected_cells.parquet')).to_table(filter=ds.field('group_id').isin(groups.group_id.tolist())).to_pandas()
    excluded = bank[bank.group_id.isin(pilot.group_id) & (bank.group_cell_index >= 750)].copy()
    assert len(excluded) == 860 * 250 and excluded.cell_hash.is_unique
    assert set(excluded.cell_hash).issubset(set(m.cell_hash)), 'Canonical test hash/metadata mismatch'
    treated = m[m.group_id.isin(pilot.group_id) & ~m.cell_hash.isin(excluded.cell_hash)].copy()
    counts = treated.groupby('group_id').size().reindex(pilot.group_id).to_numpy()
    assert np.array_equal(counts, pilot.training_available.to_numpy()), 'Full pilot capacity mismatch'
    assert len(treated) == 1998239
    treated['role'] = 'pilot'
    ctrl_hash = bank[bank.group_id.isin(control.group_id)].cell_hash
    ctrl = m[m.cell_hash.isin(ctrl_hash)].copy()
    assert len(ctrl) == 7500 and ctrl.groupby('group_id').size().eq(750).all()
    ctrl['role'] = 'control'
    selected = pd.concat([treated, ctrl], ignore_index=True)
    selected = selected.merge(groups[['group_id', 'drug', 'rho']], validate='many_to_one')
    selected = selected.sort_values(['group_id', 'cell_hash']).reset_index(drop=True)
    selected['row'] = np.arange(len(selected), dtype=np.int64)
    assert set(selected.cell_hash).isdisjoint(set(excluded.cell_hash))
    # This split is pilot-internal and is restored to formal pilot training later.
    selected['calibration_validation'] = False
    calibration = []
    for gid, c in selected[selected.role == 'pilot'].groupby('group_id'):
        rng = np.random.default_rng(seed('V27_PILOT_CALIBRATION_ORDER', int(gid)))
        order = c.row.to_numpy()[rng.permutation(len(c))]
        selected.loc[order[:128], 'calibration_validation'] = True
        calibration.append({'group_id': int(gid), 'validation_rows': order[:128].tolist(), 'training_rows': order[128:].tolist()})
    assert int(selected.calibration_validation.sum()) == 110080
    selected.to_parquet(out, index=False)
    excluded.to_parquet(ROOT / 'plan/EXCLUDED_PILOT_TEST_HASHES.parquet', index=False)
    groups.to_csv(ROOT / 'data/PILOT_GROUPS.csv', index=False)
    save(ROOT / 'plan/CALIBRATION_UID_ORDER.json', calibration)
    save(ROOT / 'PILOT_METADATA_READY.json', dict(status='PASS_FULL_PILOT_UID_ISOLATION', pilot_cells=1998239,
        controls=7500, pilot_conditions=860, official_test_hashes_excluded=215000,
        internal_validation_cells=110080, calibration_training_capacity=1888159,
        UID_sha256=sha(out), excluded_hashes_sha256=sha(ROOT / 'plan/EXCLUDED_PILOT_TEST_HASHES.parquet'),
        calibration_order_sha256=sha(ROOT / 'plan/CALIBRATION_UID_ORDER.json'),
        formal_test_expression_read=False, unacquired_expression_read=False,
        seconds=time.monotonic()-start))
    print('PILOT_UIDS_READY', len(selected), flush=True)


if __name__ == '__main__':
    main()
