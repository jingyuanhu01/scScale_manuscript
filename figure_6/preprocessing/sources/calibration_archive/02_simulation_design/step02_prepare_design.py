"""STEP 02 — Prepare identities and batches only; never import training or submit jobs.
01 inventory -> 02 frozen design -> 03 PRnet burn-in training -> 04 simulation
-> 05 descriptive gain/distance outputs. No post-simulation model fitting.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INVENTORY = ROOT / '01_pilot_inventory/results/pilot_counts_per_combination.csv'
SOURCE = Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')
OUT = HERE / 'design'
MASTER_SEED = 2026111202
GROUPS = [('old_line_new_drug', 4), ('new_line_old_drug', 4), ('new_line_new_drug', 4), ('random', 8)]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def md_table(frame):
    def clean(v):
        return str(v).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| '+' | '.join(map(clean, frame.columns))+' |',
        '| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(map(clean, row))+' |' for row in frame.itertuples(index=False, name=None)])

# 02A — Validate the exact 4 x 36 universe, UID uniqueness, and evaluation exclusion.
t = pd.read_csv(INVENTORY).sort_values('pair_id').reset_index(drop=True)
c = pd.read_csv(SOURCE / 'conditions.csv').set_index('pair_id')
assert len(t) == 144 and not t.duplicated(['cell_line', 'drug']).any()
assert set(t.pair_id) == set(c.index[c.pilot])
t['drug_index'] = t.pair_id.map(c.drug_index)
lines = sorted(t.cell_line.unique())
drug_ids = sorted(t.drug_index.unique().tolist())
assert len(lines) == 4 and len(drug_ids) == 36
heldout = set(pd.read_parquet(SOURCE / 'heldout_uids.parquet').cell_uid)
seen = set()
ledger_hashes = {}
for row in t.itertuples():
    path = SOURCE / 'orders' / f'p{row.pair_id:03d}.parquet'
    cells = pd.read_parquet(path)
    ids = set(cells.cell_uid)
    assert cells.cell_uid.notna().all() and len(ids) == len(cells)
    assert len(ids) == row.unique_cells_excluding_fixed_evaluation
    assert not ids & heldout and not ids & seen
    seen.update(ids)
    ledger_hashes[str(row.pair_id)] = digest(path)
assert len(seen) == 306753
names = t.drop_duplicates('drug_index').set_index('drug_index').drug.to_dict()
lookup = t.set_index('pair_id')

# 02B — Six line pairs, two complementary 18-drug sets per pair.
# Drug partitioning and batch draws depend only on identity and fixed seeds, never outcomes.
burns, burn_members, membership, summaries, partitions = [], [], [], [], []
for pair_no, line_pair in enumerate(combinations(lines, 2), start=1):
    partition_seed = MASTER_SEED + pair_no
    shuffled = np.random.default_rng(partition_seed).permutation(drug_ids)
    for half_no, half in enumerate(['A', 'B']):
        burn_no = (pair_no - 1)*2 + half_no + 1
        burn_id = f'B{burn_no:02d}'
        old_drugs = sorted(map(int, shuffled[half_no*18:(half_no+1)*18]))
        old_lines = set(line_pair)
        is_old_line = t.cell_line.isin(old_lines)
        is_old_drug = t.drug_index.isin(old_drugs)
        burn = t.loc[is_old_line & is_old_drug]
        assert len(burn) == 36
        pools = {
            'old_line_new_drug': t.loc[is_old_line & ~is_old_drug],
            'new_line_old_drug': t.loc[~is_old_line & is_old_drug],
            'new_line_new_drug': t.loc[~is_old_line & ~is_old_drug],
            'random': t.loc[~(is_old_line & is_old_drug)]}
        assert [len(pools[g]) for g, _ in GROUPS] == [36, 36, 36, 108]
        record = dict(burn_id=burn_id, line_pair_id=pair_no, drug_half=half,
            cell_lines=';'.join(line_pair), drug_indices=';'.join(map(str, old_drugs)),
            combinations=36, unique_cells=int(burn.unique_cells_excluding_fixed_evaluation.sum()),
            previous_training_cells=int(burn.existing_training_pool.sum()),
            former_reserve_cells=int(burn.calibration_or_development_reserve.sum()),
            identity_partition_seed=partition_seed, model_seed=MASTER_SEED+10000,
            training_shuffle_seed=MASTER_SEED+20000+burn_no)
        burns.append(record)
        partitions.append(dict(burn_id=burn_id, cell_lines=list(line_pair),
            drug_indices=old_drugs, drug_names=[names[j] for j in old_drugs],
            pair_ids=list(map(int,burn.pair_id))))
        for r in burn.itertuples():
            burn_members.append(dict(burn_id=burn_id,pair_id=r.pair_id,cell_line=r.cell_line,
                drug=r.drug,drug_index=r.drug_index,unique_cells=r.unique_cells_excluding_fixed_evaluation))

        # 02C — 20 fixed 10-combination batches per burn-in; equal cells per combination.
        unique_batches = set()
        trajectory_no = 0
        for group_no, (group, number) in enumerate(GROUPS):
            for repeat in range(1, number+1):
                trajectory_no += 1
                trajectory_id = f'{burn_id}_T{trajectory_no:02d}'
                seed = MASTER_SEED + 100000 + burn_no*1000 + group_no*100 + repeat
                rng = np.random.default_rng(seed)
                pool_ids = pools[group].pair_id.to_numpy()
                # Reject identical entire batches; overlap of individual combinations is allowed.
                redraws = 0
                while True:
                    chosen = tuple(sorted(map(int,rng.choice(pool_ids,10,replace=False))))
                    if chosen not in unique_batches: break
                    redraws += 1
                unique_batches.add(chosen)
                assert len(set(chosen)) == 10 and not set(chosen) & set(burn.pair_id)
                selected = lookup.loc[list(chosen)]
                capacities = selected.unique_cells_excluding_fixed_evaluation.to_numpy()
                category_counts = Counter()
                for position, j in enumerate(chosen):
                    r = lookup.loc[j]
                    category = ('old_line_new_drug' if r.cell_line in old_lines else
                                'new_line_old_drug' if r.drug_index in old_drugs else 'new_line_new_drug')
                    category_counts[category] += 1
                    membership.append(dict(burn_id=burn_id,trajectory_id=trajectory_id,
                        assigned_group=group,actual_group=category,pair_id=j,
                        cell_line=r.cell_line,drug=r.drug,drug_index=int(r.drug_index),
                        available_unique_cells=int(r.unique_cells_excluding_fixed_evaluation),
                        cells_per_step=10,
                        cell_order_seed=MASTER_SEED+1000000+burn_no*100000+trajectory_no*1000+position))
                summaries.append(dict(burn_id=burn_id,trajectory_id=trajectory_id,group=group,
                    batch_seed=seed,identical_batch_redraws=redraws,
                    pair_ids=';'.join(map(str,chosen)),combinations=10,
                    old_line_new_drug=category_counts['old_line_new_drug'],
                    new_line_old_drug=category_counts['new_line_old_drug'],
                    new_line_new_drug=category_counts['new_line_new_drug'],
                    minimum_combination_capacity=int(min(capacities)),
                    maximum_complete_100_cell_steps=int(min(capacities)//10)))

# 02D — Design invariants: exact exposure balance and group counts.
b = pd.DataFrame(burns)
bm = pd.DataFrame(burn_members)
m = pd.DataFrame(membership)
s = pd.DataFrame(summaries)
assert len(b) == 12 and len(s) == 240 and len(m) == 2400
assert bm.groupby('pair_id').size().eq(3).all() and bm.pair_id.nunique()==144
assert all(sum(line in p['cell_lines'] for p in partitions)==6 for line in lines)
assert all(sum(drug in p['drug_indices'] for p in partitions)==6 for drug in drug_ids)
assert not m.duplicated(['trajectory_id','pair_id']).any()
for burn_id, part in s.groupby('burn_id'):
    assert part.groupby('group').size().to_dict() == dict(GROUPS)
    assert len(set(part.pair_ids)) == 20
    pair = b.set_index('burn_id').loc[burn_id]
    for group, count in GROUPS:
        selected = m[(m.burn_id==burn_id)&(m.assigned_group==group)]
        if group != 'random': assert selected.actual_group.eq(group).all()
common_steps = int(s.maximum_complete_100_cell_steps.min())
s['common_capacity_steps'] = common_steps
s['common_capacity_cells'] = common_steps*100
assert (m.available_unique_cells >= common_steps*10).all()
coverage = m.groupby(['burn_id','assigned_group']).agg(
    selected_slots=('pair_id','size'),distinct_combinations=('pair_id','nunique'),
    distinct_lines=('cell_line','nunique'),distinct_drugs=('drug','nunique')).reset_index()

# 02E — Review artifacts only. No expression materialization, GPU requests, or training.
OUT.mkdir(exist_ok=True)
for filename, frame in [('burnins.csv',b),('burnin_combinations.csv',bm),
        ('trajectory_batches.csv',s),('trajectory_combinations.csv',m),
        ('batch_coverage.csv',coverage),('drug_dictionary.csv',t[['drug_index','drug']].drop_duplicates().sort_values('drug_index'))]:
    frame.to_csv(OUT/filename,index=False)
(OUT/'burnin_identities.json').write_text(json.dumps(partitions,indent=2)+'\n')
manifest = dict(stage='02 — Design prepared for review; training not launched',master_seed=MASTER_SEED,
    scope='12 PRnet inner burn-ins, 240 simulation trajectories, descriptive gains and distances only. No post-simulation fitted model.',
    universe_cells=306753,universe_combinations=144,burnins=12,trajectories=240,
    batches_per_burn=dict(GROUPS),combinations_per_batch=10,cells_per_combination_per_step=10,
    common_capacity_steps=common_steps,common_capacity_cells_per_trajectory=common_steps*100,
    proposed_common_endpoint_steps=common_steps, endpoint_status='Proposed maximum common feasible endpoint, for review; no training launched',
    cells_included='All unique non-fixed-evaluation cells, including former calibration/development reserves; controls excluded from counts.',
    cell_sampling='Future simulation: concatenate eligible roles, sort by cell_uid, permute once using stored cell_order_seed; consume 10 new UIDs per step. No cell may repeat within a trajectory. The order seed alone is not a materialized cell ledger.',
    batch_sampling='Uniform combinations without replacement within each batch. Across batches reuse is allowed; identical whole batches are rejected within a burn-in. Random batches draw from all 108 non-burn-in combinations.',
    model_initialization='Same model initialization seed across burn-ins, to isolate composition; no claim of independent initialization replicates.',
    paired_training_control='One pilot-only continuation reference per burn-in proposed separately from the 240 acquisition trajectories; exact update/RNG pairing belongs to training protocol, not implemented here.',
    inference_limits='Shared cells, lines, drugs and burn-in checkpoints make trajectories dependent. Four line identities only; equal per-combination cell acquisition differs from uniform per-cell sampling.',
    audits=dict(uid_duplicates=0,fixed_evaluation_overlap=0,pilot_combinations_per_burn=36,
        exposures_per_line=6,exposures_per_drug=6,exposures_per_combination=3,
        all_batch_members_outside_own_burn=True,all_group_labels_verified=True,
        all_common_endpoint_capacities_verified=True),
    input_hashes={'inventory':digest(INVENTORY),'conditions':digest(SOURCE/'conditions.csv'),
                  'heldout_uids':digest(SOURCE/'heldout_uids.parquet')},
    source_ledger_sha256=ledger_hashes,script_sha256=digest(Path(__file__)),
    output_hashes={p.name:digest(p) for p in OUT.iterdir() if p.suffix in ['.csv','.json'] and p.name!='DESIGN_MANIFEST.json'})
(OUT/'DESIGN_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
review=['# Step 02 — Inner burn-ins and simulation batches',
    'Design prepared for review only. No PRnet training, GPU allocation, simulation execution, or post-simulation model fitting has been performed.',
    '## Pipeline labels',
    '01: UID inventory. 02A: universe/UID audit. 02B: balanced burn-in identities. 02C: fixed batches. 02D: invariant/capacity checks. 02E: review exports. Later: 03 PRnet training; 04 simulation; 05 descriptive gains/distances only.',
    '## Sampling contract',
    'Each of the six cell-line pairs receives two complementary 18-drug sets. Each burn-in uses all non-fixed-evaluation cells in its 36 combinations, including former calibration/development reserves. Every line and drug appears in six burn-ins; every combination appears in three.',
    'Per burn-in: four old-line/new-drug, four new-line/old-drug, four new-line/new-drug and eight random batches. Each contains ten fixed distinct combinations. Selection is uniform over combinations, independent of outcomes. Individual combinations may recur across batches; identical whole batches within a burn-in are excluded.',
    f'Each step acquires ten unused cells per combination (100 total). The maximum common complete endpoint is **{common_steps} steps = {common_steps*100:,} acquired cells per trajectory**, or {common_steps*10} cells per selected combination. This is the proposed endpoint for review, not an executed run.',
    'Each burn-in has 20 simulation trajectories. All 20 branches restore their own burn-in model/optimizer/RNG. Cell-order seeds are frozen but individual-cell acquisition ledgers are not materialized yet.',
    'Fixed evaluation UIDs remain excluded. Existing training array files omit reserves: training implementation must correctly include their separate source rows rather than treating normalized array length as the full pilot.',
    '## Burn-in summary',md_table(b[['burn_id','cell_lines','drug_half','unique_cells','previous_training_cells','former_reserve_cells']]),
    '## Exact identities and batches',
    'Drug IDs below are original zero-based drug_index values. Pair IDs are original source pair_id values. Names are retained in the accompanying dictionaries and long-form membership CSVs.']
for identity in partitions:
    bid=identity['burn_id']
    review += [f'### {bid}: '+', '.join(identity['cell_lines']),
        '**Burn-in drugs:** '+ '; '.join(f'{j}: {names[j]}' for j in identity['drug_indices']),
        md_table(s.loc[s.burn_id.eq(bid),['trajectory_id','group','pair_ids','old_line_new_drug','new_line_old_drug','new_line_new_drug','maximum_complete_100_cell_steps']])]
review += ['## Audit and scope',
    'Verified 306,753 unique non-evaluation UIDs, zero duplicates across combinations, and zero overlap with the full fixed evaluation set. Verified 12 burn-ins, 240 unique trajectory IDs, 2,400 memberships, all group definitions, balanced burn-in exposure, and common endpoint capacity.',
    'The simulation groups are defined relative to the initial inner burn-in and remain fixed. Old-line/old-drug acquisition is unavailable because all cells in those combinations are in the burn-in.',
    'No regression, scaling-law, or distance-to-gain model will be fitted after simulation. PRnet burn-in fitting is still required in later stage 03. A pilot-only continued-training control is proposed separately; it is not included among these 240 batches.',
    'Reproducibility: step02_prepare_design.py, fixed seeds, input/output hashes, UID ledger hashes and DESIGN_MANIFEST.json. No raw cell data are copied into this design folder.']
(HERE/'DESIGN_REVIEW.md').write_text('\n\n'.join(review)+'\n')
print(b[['burn_id','cell_lines','drug_half','unique_cells']].to_string(index=False))
print('GROUP TOTALS',s.group.value_counts().to_dict())
print('COMMON ENDPOINT',common_steps,'steps;',common_steps*100,'cells')
print('ALL DESIGN AUDITS PASSED')
