from pathlib import Path
import json,shutil,hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/W.name;R.mkdir(exist_ok=True)
J=W.parent;P=R.parent/'tahoe_pilot/expanded_20x20_20261025';S=J/'tahoe_STATE_18drug_3line_20261027';D=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
T=pd.read_csv(S/'conditions.csv');assert (T.pair_id.values==np.arange(len(T))).all();oldpilot=T.pilot.copy();pilotdrugs=T.loc[oldpilot,'drug'].unique();pilotlines=['A498','C32','J82','PANC-1'];pilot=(T.drug.isin(pilotdrugs)&T.cell_name.isin(pilotlines)&(T.pair_id<400));assert pilot.sum()==72
changed=T.loc[pilot & (T.role=='B'),['pair_id','cell_name','drug']];assert len(changed)==1
T.loc[pilot,'role']='A';T['pilot']=pilot;eligible=(T.pair_id<400)&(T.role!='B');T['eligible']=eligible;T.to_csv(W/'conditions.csv',index=False)
C=pd.read_csv(P/'conditions.csv');C=C[C.plate=='plate6'].merge(T.loc[eligible,['pair_id','cell_name','drug']],left_on=['cell_name','drug_clean'],right_on=['cell_name','drug'],validate='one_to_one');C['group_id']=C.pair_id
f=(ds.field('plate')=='plate6')&ds.field('sample').isin(C['sample'].unique().tolist())&ds.field('cell_name').isin(C.cell_name.unique().tolist())&(ds.field('pass_filter')=='full')
c=ds.dataset(D/'metadata/obs_metadata.parquet',format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],filter=f).to_pandas()
for k in ['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID']:c[k]=c[k].astype(str)
c=c.merge(C[['plate','sample','cell_name','cell_line','group_id','pair_id','n_cells']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one')
c['cell_uid']=c[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].agg('|'.join,axis=1);assert c.cell_uid.is_unique
actual=c.groupby('pair_id').size();expected=C.set_index('pair_id').n_cells;assert actual.sort_index().equals(expected.sort_index().astype('int64'))
old=pd.read_parquet(R.parent/'tahoe_STATE_matched_stratified_20261027/cached_cell_uids.parquet');rr=np.load(S/'test_rows.npy');protected=set()
for pair in T.loc[eligible,'pair_id']:
 q=old[old.pair_id==pair].set_index('group_cell_index');protected.update(q.loc[rr[pair],'cell_uid'])
assert len(protected)==eligible.sum()*250 and len(set(c.cell_uid)&protected)==len(protected)
c=c[~c.cell_uid.isin(protected)].sort_values(['pair_id','cell_uid']).reset_index(drop=True);c['group_cell_index']=c.groupby('pair_id').cumcount();c.to_parquet(R/'cells.parquet',index=False)
G=T.loc[eligible].copy();G['group_id']=G.pair_id;G['available_cells']=G.pair_id.map(c.groupby('pair_id').size());G['calibration_validation_cells']=np.where(G.pilot,250,0);G['training_cells']=G.available_cells-G.calibration_validation_cells;assert (G.training_cells>=500).all();G.to_csv(R/'groups.csv',index=False);G.to_csv(W/'groups.csv',index=False)
for name in ['genes.csv','shards.json']:shutil.copy2(P/name,R/name)
(R/'config.json').write_text(json.dumps({'extract_chunks':16}));shutil.copy2(S/'architecture.json',W/'architecture.json')
receipt=dict(pilot_pairs=int(pilot.sum()),eligible_pairs=int(eligible.sum()),online_benchmark_pairs=int((eligible&~pilot).sum()),cells=int(len(c)),protected_test_cells_excluded=len(protected),pilot_validation_cells=72*250,benchmark_full_1000_batches=int((G.loc[~G.pilot,'training_cells']//1000).sum()),pilot_lines=pilotlines,reclassified_B_to_A=changed.to_dict('records'),source='original plate6 20x20 identities; full-QC cells, uncapped',architecture='existing official small-panel STATE SE2048 to gene1977; 4 layers width256; unchanged from 20x20 benchmark',min_training_cells=int(G.training_cells.min()))
assert receipt['benchmark_full_1000_batches']>=100
(W/'PREPARED.json').write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
