from pathlib import Path
import json
import numpy as np,pandas as pd
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_matched_stratified_20261027');cfg=json.loads((W/'PANEL.json').read_text());N=cfg['n_pairs'];lookup=pd.read_csv(W/'lookup.csv');mapping=[]
assert not (W/'NEW_CONTROL_ALIGNMENT.json').exists()
for i in range(5):
 name=lookup.loc[lookup.pair_id==N+i,'cell_name'].iloc[0];dest=20+cfg['new_lines'].index(name);mapping.append(dict(source_row=20+i,destination_row=dest,line=name,source_group=N+i))
for name in ['controls_expression','controls_SE']:
 x=np.load(R/f'{name}.npy');out=x.copy()
 for row in mapping:out[row['destination_row']]=x[row['source_row']]
 np.save(R/f'{name}_aligned.npy',out);(R/f'{name}_aligned.npy').replace(R/f'{name}.npy')
# Verify every cached native-control UID belongs to the line assigned to the SE row.
meta=pd.read_parquet(R/'new_cells.parquet');checks=[]
for row in mapping:
 i=row['source_group']-N;uid=pd.read_csv(R/f'raw_control_{i}.csv').cell_uid;matched=meta.set_index('cell_uid').loc[uid];assert matched.cell_name.eq(row['line']).all() and len(matched)==750;checks.append(dict(**row,cells=750,UID_line_verified=True))
if (R/'reference.npz').exists():(R/'reference.npz').rename(R/'reference_before_new_line_alignment.npz')
(W/'NEW_CONTROL_MAPPING_PENDING.json').write_text(json.dumps(dict(mapping=checks),indent=2));print(checks,flush=True)
