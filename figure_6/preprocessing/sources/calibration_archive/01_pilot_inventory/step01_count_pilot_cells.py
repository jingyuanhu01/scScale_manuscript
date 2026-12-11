"""Step 01: Count Sijia pilot cell identities; no training or data-split mutation.
Run on the lab with the geneformer_shared_chat_reuse/env/bin/python interpreter.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

SOURCE = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')
PRNET = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1')
OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# 01A: Freeze identities from Sijia's existing pilot flag, cross-check PRnet panel.
conditions = pd.read_csv(SOURCE / 'conditions.csv')
panel = np.load(PRNET / 'prepared/panel.npz')
assert conditions.pair_id.is_unique
assert np.array_equal(conditions.pair_id, np.arange(len(conditions)))
assert np.array_equal(conditions.pilot, panel['pilot'])
pilot = conditions.loc[conditions.pilot].copy()
assert len(pilot) == 144
assert pilot.cell_name.nunique() == 4 and pilot.drug.nunique() == 36
assert not pilot.duplicated(['cell_name', 'drug']).any()

# 01B: Explicit UID exclusion against the full fixed 1,200-condition evaluation set.
heldout = pd.read_parquet(SOURCE / 'heldout_uids.parquet')
assert heldout.cell_uid.notna().all() and heldout.cell_uid.is_unique
heldout_ids = set(heldout.cell_uid)
groups = pd.read_csv(SOURCE / 'groups.csv').set_index('pair_id')
seen = set()
rows = []
provenance = []
for row in pilot.itertuples():
    j = int(row.pair_id)
    path = SOURCE / 'orders' / f'p{j:03d}.parquet'
    cells = pd.read_parquet(path)
    assert cells.cell_uid.notna().all() and cells.cell_uid.is_unique
    assert set(cells.role) <= {'training', 'calibration_validation', 'development_reserve'}
    cell_ids = set(cells.cell_uid)
    assert not (cell_ids & seen), f'Cross-combination duplicates: {j}'
    assert not (cell_ids & heldout_ids), f'Evaluation overlap: {j}'
    seen.update(cell_ids)
    train = cells.loc[cells.role.eq('training')]
    reserve = cells.loc[~cells.role.eq('training')]
    array = np.load(SOURCE / 'normalized' / f'p{j:03d}.npy', mmap_mode='r')
    assert np.array_equal(train.array_row.to_numpy(), np.arange(len(train)))
    assert len(train) == len(array) == int(groups.loc[j, 'training_cells']) == int(panel['available'][j])
    assert len(reserve) == 250
    eval_count = int(heldout.pair_id.eq(j).sum())
    assert eval_count == 250
    rows.append(dict(pair_id=j, cell_line=row.cell_name, cell_line_id=row.cell_line,
                     drug=row.drug, unique_cells_excluding_fixed_evaluation=len(cell_ids),
                     existing_training_pool=len(train), calibration_or_development_reserve=len(reserve),
                     reserve_role=';'.join(sorted(reserve.role.unique())), fixed_evaluation_excluded=eval_count, duplicate_uids=0, evaluation_overlap=0))
    provenance.append(dict(pair_id=j, ledger=str(path), resolved_ledger=str(path.resolve()),
                           sha256=sha256(path), normalized_array=str((SOURCE / 'normalized' / f'p{j:03d}.npy').resolve())))

# 01C: Reconcile and export counts. Do not change allocation of reserved cells.
counts = pd.DataFrame(rows)
total = int(counts.unique_cells_excluding_fixed_evaluation.sum())
assert total == len(seen)
counts.to_csv(OUT / 'pilot_counts_per_combination.csv', index=False)
matrix = counts.pivot(index='drug', columns='cell_line', values='unique_cells_excluding_fixed_evaluation').sort_index()
matrix.to_csv(OUT / 'pilot_counts_matrix.csv')
line_totals = counts.groupby('cell_line')[['unique_cells_excluding_fixed_evaluation', 'existing_training_pool', 'calibration_or_development_reserve', 'fixed_evaluation_excluded']].sum()
line_totals.to_csv(OUT / 'pilot_counts_by_line.csv')
receipt = dict(step='01 — Pilot unique-cell inventory', source=str(SOURCE),
    combinations=len(counts), cell_lines=sorted(counts.cell_line.unique().tolist()), drugs=36,
    total_unique_cells_excluding_fixed_evaluation=total,
    existing_training_pool=int(counts.existing_training_pool.sum()),
    calibration_or_development_reserve=int(counts.calibration_or_development_reserve.sum()),
    fixed_evaluation_cells_excluded=int(counts.fixed_evaluation_excluded.sum()),
    duplicate_uids=0, evaluation_overlap=0,
    unique_cell_definition='cell_uid: plate | sample | BARCODE_SUB_LIB_ID | cell_line; distinct cells from biological replicates are retained, never resampled or duplicated',
    scope='Existing curated Sijia panel and UID ledgers, not a fresh raw-dataset extraction. Calibration reserve is included only in the all-non-fixed-evaluation count; no split was changed.',
    checks='Pilot flags match original PRnet; complete 4x36 Cartesian panel; per-ledger and global UID uniqueness; disjoint from all 300000 fixed evaluation UIDs; training counts agree with array headers, groups.csv and panel.npz.',
    training_implemented=False, training_launched=False,
    input_hashes={name:sha256(SOURCE/name) for name in ['conditions.csv','groups.csv','heldout_uids.parquet']},
    script_sha256=sha256(Path(__file__)), ledgers=provenance)
(OUT / 'audit_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(line_totals.to_string())
print('TOTAL UNIQUE NON-EVALUATION:', total)
print('ALL UNIQUENESS, SPLIT AND ARRAY-COUNT CHECKS PASSED')
print(matrix.to_csv())
