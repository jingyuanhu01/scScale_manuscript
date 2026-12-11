"""Prepare an outcome-independent nested panel; never train or edit source data."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

HERE = Path(__file__).resolve().parent
ROOT = Path('/n/netscratch/rongma_lab/Lab/jingyuan')
CAL = ROOT / 'tahoe_STATE_random_calibration_20261030_v2'
BASE = ROOT / 'tahoe_STATE_combined_18x4_20261030'
LIVE = CAL / '08_benchmark_count_distance_indicator'
OLD_PANEL = ROOT / 'tahoe_pilot/expanded_20x20_20261025'
OUT = (HERE / 'runtime').resolve() / 'expansion20x20'


def main():
    OUT.mkdir(exist_ok=True)
    for name in ['normalized', 'orders', 'logs']:
        (OUT / name).mkdir(exist_ok=True)
    t = pd.read_csv(CAL / 'conditions.csv')
    t = t[t.pair_id.lt(400)].sort_values('pair_id').reset_index(drop=True)
    assert len(t) == 400 and t.pilot.sum() == 72
    assert t.cell_name.nunique() == t.drug.nunique() == 20
    assert not t.duplicated(['cell_name', 'drug']).any()
    missing = []
    for j in t.pair_id:
        source = next((p for p in [LIVE, BASE]
                       if (p / 'normalized' / f'p{j:03d}.npy').exists()), None)
        if source is None:
            missing.append(int(j))
            continue
        for folder, suffix in [('normalized', '.npy'), ('orders', '.parquet')]:
            origin = source / folder / f'p{j:03d}{suffix}'
            target = OUT / folder / origin.name
            assert origin.exists()
            if not target.exists():
                target.symlink_to(origin)
            assert target.resolve() == origin.resolve()
    assert not t[t.pair_id.isin(missing)].pilot.any()
    old = pd.read_parquet(ROOT / 'tahoe_STATE_matched_stratified_20261027/cached_cell_uids.parquet')
    rows = np.load('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_STATE_18drug_3line_20261027/test_rows.npy')
    held = []
    for j in t.pair_id:
        q = old[old.pair_id.eq(j)].set_index('group_cell_index')
        held.extend({'pair_id': int(j), 'cell_uid': u} for u in q.loc[rows[j], 'cell_uid'])
    held = pd.DataFrame(held)
    assert len(held) == 100000 and held.cell_uid.is_unique
    original = pd.read_parquet(LIVE / 'heldout_uids.parquet')
    assert set(map(tuple, original[['pair_id', 'cell_uid']].values)) <= set(map(tuple, held.values))
    held.to_parquet(OUT / 'heldout_uids.parquet', index=False)
    c = pd.read_csv(OLD_PANEL / 'conditions.csv')
    c = c[c.plate.eq('plate6')].merge(t[t.pair_id.isin(missing)][['pair_id', 'cell_name', 'drug']],
        left_on=['cell_name', 'drug_clean'], right_on=['cell_name', 'drug'], validate='one_to_one')
    assert len(c) == len(missing)
    c['group_id'] = c.pair_id
    filt = ((ds.field('plate') == 'plate6') & ds.field('sample').isin(c['sample'].unique().tolist())
            & ds.field('cell_name').isin(c.cell_name.unique().tolist()) & (ds.field('pass_filter') == 'full'))
    d = Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
    cells = ds.dataset(d / 'metadata/obs_metadata.parquet', format='parquet').to_table(
        columns=['plate', 'sample', 'cell_name', 'cell_line', 'BARCODE_SUB_LIB_ID', 'tscp_count'], filter=filt).to_pandas()
    for name in ['plate', 'sample', 'cell_name', 'cell_line', 'BARCODE_SUB_LIB_ID']:
        cells[name] = cells[name].astype(str)
    cells = cells.merge(c[['plate', 'sample', 'cell_name', 'cell_line', 'group_id', 'pair_id', 'n_cells']],
        on=['plate', 'sample', 'cell_name', 'cell_line'], validate='many_to_one')
    cells['cell_uid'] = cells[['plate', 'sample', 'BARCODE_SUB_LIB_ID', 'cell_line']].agg('|'.join, axis=1)
    assert cells.cell_uid.is_unique
    assert cells.groupby('pair_id').size().sort_index().equals(c.set_index('pair_id').n_cells.sort_index().astype('int64'))
    cells = cells[~cells.cell_uid.isin(held.cell_uid)].sort_values(['pair_id', 'cell_uid']).reset_index(drop=True)
    cells['group_cell_index'] = cells.groupby('pair_id').cumcount()
    cells.to_parquet(OUT / 'cells.parquet', index=False)
    groups = []
    for row in t.itertuples(index=False):
        record = row._asdict()
        if row.pair_id in missing:
            n = int(cells.pair_id.eq(row.pair_id).sum())
        else:
            n = len(np.load(OUT / 'normalized' / f'p{row.pair_id:03d}.npy', mmap_mode='r'))
        record.update(group_id=int(row.pair_id), training_cells=n, eligible=True, role='A')
        assert n - (250 if row.pilot else 0) >= 250
        groups.append(record)
    pd.DataFrame(groups).to_csv(OUT / 'groups.csv', index=False)
    t['eligible'] = True
    t['role'] = 'A'
    t.to_csv(OUT / 'conditions.csv', index=False)
    for name in ['genes.csv', 'shards.json', 'source_pipeline.py']:
        shutil.copy2(CAL / '05_benchmark_joint_20x10' / name, OUT / name)
    (OUT / 'config.json').write_text(json.dumps({'extract_chunks': 16}, indent=2) + '\n')
    for name in ['chemical.npy', 'controls_SE.npy', 'controls_expression.npy', 'test.npy']:
        target = OUT / name
        if not target.exists():
            target.symlink_to(LIVE / name)
    plan = dict(status='METADATA_READY_NATIVE_COUNTS_EXTRACTION_REQUIRED',
        panel_selection='All original first400 combinations, fixed before expansion outcomes',
        combinations=400, drugs=20, cell_lines=20, pilot_pairs=72, pilot_cells=18000,
        existing_training_caches=400-len(missing), missing_cache_ids=missing,
        missing_native_training_cells=len(cells), heldout_cells=100000,
        original_200_condition_heldout_UIDs_unchanged=True,
        training_cells=int(pd.DataFrame(groups).training_cells.sum()),
        model_and_training='Exact verified JY3 4x256 model and 10adapt+100replay updates per250 acquired cells',
        source_data_read_only=True, expanded_GPU_training_started=False,
        normalization='Exact teammate native-count binomial thinning and log1p panel-library normalization; same seeds indexed by pair_id',
        extraction_chunks=16, data_root=str(OUT),
        extraction_source_sha256=hashlib.sha256((OUT/'source_pipeline.py').read_bytes()).hexdigest())
    (OUT / 'EXPANSION_PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    (HERE / 'EXPANSION_PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps(plan, indent=2), flush=True)


if __name__ == '__main__':
    main()
