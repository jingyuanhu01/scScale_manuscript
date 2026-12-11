
from pathlib import Path
import pandas as pd,numpy as np,json,shutil,pyarrow.dataset as ds
W=Path(__file__).parent;B=W.parent;D=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
if (W/'PREPARED.json').exists():raise SystemExit('already prepared')
a=pd.read_csv(W/'conditions.csv');c=pd.read_csv(W/'controls.csv');a['drug']=a.drug_clean;a['kind']='treated';c['drug']='DMSO_TF';c['kind']='control'
lookup=pd.concat([a,c],ignore_index=True);groups=lookup[['plate','cell_name','cell_line','drug','kind']].drop_duplicates().sort_values(['plate','kind','cell_name','drug']).reset_index(drop=True);groups['group_id']=np.arange(len(groups));lookup=lookup.merge(groups,on=['plate','cell_name','cell_line','drug','kind'],validate='many_to_one');groups.to_csv(W/'groups.csv',index=False)
f=ds.field('plate').isin(['plate6','plate14'])&ds.field('sample').isin(lookup['sample'].unique().tolist())&ds.field('cell_name').isin(groups.cell_name.unique().tolist())&(ds.field('pass_filter')=='full')
cells=ds.dataset(D/'metadata/obs_metadata.parquet',format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],filter=f).to_pandas();cells['cell_name']=cells.cell_name.astype(str);cells['cell_line']=cells.cell_line.astype(str);cells=cells.merge(lookup[['plate','sample','cell_name','cell_line','group_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one');cells['cell_uid']=cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].astype(str).agg('|'.join,axis=1);assert cells.cell_uid.is_unique
# One fixed 1,000-cell measurement per group; no sampling from holdout during selection.
cells=cells.sort_values('cell_uid').groupby('group_id',group_keys=False).sample(n=1000,random_state=20261025).sort_values(['group_id','cell_uid']).reset_index(drop=True);cells['group_cell_index']=cells.groupby('group_id').cumcount();assert len(cells)==840000;cells.to_parquet(W/'cells.parquet',index=False)
for name in ['genes.csv','shards.json']:shutil.copy(B/'pilot_covariance_1977'/name,W/name)
(W/'config.json').write_text(json.dumps({'extract_chunks':32,'measurement':'one fixed 1000-cell sample per condition; full UMI matched by thinning','gene_panel':'inherited 1977 genes; originally selected using broader feasibility data, not strictly pilot-only'}));(W/'PREPARED.json').write_text(json.dumps({'cells':len(cells),'groups':len(groups)}));print('prepared',len(cells),flush=True)
