import pathlib,json
import pandas as pd,numpy as np
from scipy import sparse
W=pathlib.Path(__file__).parent
(W/'counts').mkdir(exist_ok=True)
if (W/'ASSEMBLED.json').exists():raise SystemExit('Already assembled')
xx=[];mm=[]
for i in range(32):
 r=json.loads((W/'extracted'/f'chunk_{i:02d}.json').read_text())
 if r['cells']:xx.append(sparse.load_npz(W/'extracted'/f'chunk_{i:02d}_counts.npz'));mm.append(pd.read_parquet(W/'extracted'/f'chunk_{i:02d}_cells.parquet'))
X=sparse.vstack(xx,format='csr');m=pd.concat(mm,ignore_index=True);expected=pd.read_parquet(W/'cells.parquet');assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
for gid,b in m.groupby('group_id'):
 ix=b.sort_values('group_cell_index').index.to_numpy();meta=m.loc[ix].reset_index(drop=True);assert np.array_equal(meta.group_cell_index,np.arange(len(ix)));sparse.save_npz(W/'counts'/f'g{gid:02d}.npz',X[ix]);meta.to_parquet(W/'counts'/f'g{gid:02d}_cells.parquet',index=False)
(W/'ASSEMBLED.json').write_text(json.dumps({'new_cells':len(m),'groups':len(m.group_id.unique())}));print('assembled',len(m))
