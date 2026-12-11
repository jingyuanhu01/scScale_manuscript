from pathlib import Path
import json,hashlib,shutil
import pandas as pd,numpy as np,pyarrow.dataset as ds
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/W.name;R.mkdir(exist_ok=True)
P=R.parent/'tahoe_pilot/expanded_20x20_20261025';D=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M');S=W.parent/'tahoe_STATE_18drug_3line_20261027'
T=pd.read_csv(S/'conditions.csv');T=T[T.pilot].sort_values('pair_id').reset_index(drop=True)
C=pd.read_csv(P/'conditions.csv');C=C[C.plate=='plate6'].merge(T[['pair_id','cell_name','drug']],left_on=['cell_name','drug_clean'],right_on=['cell_name','drug'],validate='one_to_one');C['group_id']=C.pair_id.map(dict(zip(T.pair_id,range(54))))
assert len(C)==54;lookup=C[['plate','sample','cell_name','cell_line','group_id','pair_id','n_cells']]
f=(ds.field('plate')=='plate6')&ds.field('sample').isin(C['sample'].unique().tolist())&ds.field('cell_name').isin(T.cell_name.unique().tolist())&(ds.field('pass_filter')=='full')
cells=ds.dataset(D/'metadata/obs_metadata.parquet',format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],filter=f).to_pandas()
for col in ['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID']:cells[col]=cells[col].astype(str)
cells=cells.merge(lookup,on=['plate','sample','cell_name','cell_line'],validate='many_to_one')
cells['cell_uid']=cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].astype(str).agg('|'.join,axis=1);assert cells.cell_uid.is_unique
counts=cells.groupby('group_id').size();expected=C.set_index('group_id').n_cells;assert counts.sort_index().equals(expected.sort_index().astype('int64'))
protected_rows=np.load(S/'test_rows.npy');cached=pd.read_parquet(R.parent/'tahoe_STATE_matched_stratified_20261027/cached_cell_uids.parquet');protected=set()
for pair in T.pair_id:
 g=cached[cached.pair_id==pair].set_index('group_cell_index');protected.update(g.loc[protected_rows[int(pair)],'cell_uid'])
assert len(protected)==54*250 and len(set(cells.cell_uid)&protected)==54*250
cells=cells[~cells.cell_uid.isin(protected)].copy();assert not set(cells.cell_uid)&protected
counts=cells.groupby('group_id').size();assert len(cells)==122157
cells=cells.sort_values(['group_id','cell_uid']).reset_index(drop=True);cells['group_cell_index']=cells.groupby('group_id').cumcount();cells.to_parquet(R/'cells.parquet',index=False)
G=T.copy();G['group_id']=np.arange(54);G['available_cells']=G.group_id.map(counts);G['online_batch_cap']=(G.available_cells//250)*250;G.to_csv(W/'available_cells.csv',index=False);G.to_csv(R/'groups.csv',index=False)
shutil.copy(P/'genes.csv',R/'genes.csv');shutil.copy(P/'shards.json',R/'shards.json');(R/'config.json').write_text(json.dumps(dict(extract_chunks=16)))
receipt=dict(cells=len(cells),groups=54,min_cells=int(counts.min()),max_cells=int(counts.max()),gene_file_sha256=hashlib.sha256((R/'genes.csv').read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((R/'cells.parquet').read_bytes()).hexdigest(),training_plate='plate6',validation_plate='plate14',sampled_cell_cap=None,original_full_qc_cells=135657,prior_protected_plate6_cells_excluded=len(protected))
(W/'PREPARED.json').write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
