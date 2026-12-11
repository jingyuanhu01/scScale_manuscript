from pathlib import Path
import json,os,hashlib,time
import numpy as np,pandas as pd
from scipy import sparse
H=Path(__file__).resolve().parent; R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112');R.mkdir(exist_ok=True);(R/'cells').mkdir(exist_ok=True)
S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1'); T=pd.read_csv(H.parent/'01_pilot_inventory/results/pilot_counts_per_combination.csv'); ids=set(T.pair_id)
for root,chosen in [(R.parent/'tahoe_STATE_combined_18x4_20261030',{j for j in ids if j<400}),(Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_large40x20_20261102_v1'),{j for j in ids if j>=400})]:
 parts=[];meta=[]
 for i in range(16):
  p=root/'extracted'/f'chunk_{i:02d}_cells.parquet'
  if not p.exists():continue
  m=pd.read_parquet(p);ix=np.flatnonzero(m.group_id.isin(chosen));x=sparse.load_npz(root/'extracted'/f'chunk_{i:02d}_counts.npz');parts.append(x[ix]);meta.append(m.iloc[ix]);del x
 x=sparse.vstack(parts,format='csr');m=pd.concat(meta,ignore_index=True);del parts,meta
 for j in sorted(chosen):
  ix=m.index[m.group_id.eq(j)].to_numpy();ix=ix[np.argsort(m.loc[ix,'group_cell_index'].values)];uids=m.loc[ix,'cell_uid'].to_numpy()
  if j<400:
   P=R.parent/'tahoe_pilot/expanded_20x20_20261025';g=pd.read_csv(P/'groups.csv');r=T[T.pair_id==j].iloc[0];g=g[(g.plate=='plate6')&(g.cell_name==r.cell_line)&(g.drug==r.drug)&(g.kind=='treated')];assert len(g)==1;old=pd.read_parquet(P/'counts'/f'g{int(g.iloc[0].group_id):02d}_cells.parquet');rate=min(1.,1000/np.median(old.full_umi))
  else:rate=min(1.,1000/np.median(m.loc[ix,'full_umi']))
  arr=np.random.default_rng(202611010000+j).binomial(x[ix].toarray().astype(np.int64),rate);arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32)
  order=pd.read_parquet(S/'orders'/f'p{j:03d}.parquet');look={u:k for k,u in enumerate(uids)};train=order[order.role=='training'].sort_values('array_row');original=np.load(S/'normalized'/f'p{j:03d}.npy',mmap_mode='r');assert np.array_equal(arr[[look[u] for u in train.cell_uid]],original),f'NORMALIZATION MISMATCH {j}'
  order=order.sort_values('cell_uid').reset_index(drop=True);a=arr[[look[u] for u in order.cell_uid]];assert np.isfinite(a).all();assert len(a)==int(T.set_index('pair_id').loc[j,'unique_cells_excluding_fixed_evaluation']);np.save(R/'cells'/f'p{j:03d}.npy',a);order.to_parquet(R/'cells'/f'p{j:03d}.parquet',index=False);print('PREPARED',j,len(a),flush=True)
 del x,m
held=set(pd.read_parquet(S/'heldout_uids.parquet').cell_uid);seen=set()
for j in sorted(ids):
 u=pd.read_parquet(R/'cells'/f'p{j:03d}.parquet').cell_uid;assert u.is_unique and not set(u)&held and not set(u)&seen;seen.update(u)
assert len(seen)==306753
(R/'CELLS_READY.json').write_text(json.dumps(dict(unique_cells=len(seen),arrays=144,training_rows_bitwise_match=True,evaluation_overlap=0,completed=time.time()),indent=2));print('CELLS_READY',len(seen),flush=True)
