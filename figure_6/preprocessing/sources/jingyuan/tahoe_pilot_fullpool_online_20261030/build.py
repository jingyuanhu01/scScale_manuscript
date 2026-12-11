from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy import sparse
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/W.name;P=R.parent/'tahoe_pilot/expanded_20x20_20261025';OLD=R.parent/'tahoe_linear_novelty_gain_20261030/prepared.npz';G=pd.read_csv(W/'available_cells.csv')
mat=[];meta=[]
for i in range(16):
 receipt=json.loads((R/'extracted'/f'chunk_{i:02d}.json').read_text())
 if receipt['cells']:
  mat.append(sparse.load_npz(R/'extracted'/f'chunk_{i:02d}_counts.npz'));meta.append(pd.read_parquet(R/'extracted'/f'chunk_{i:02d}_cells.parquet'))
X=sparse.vstack(mat,format='csr');m=pd.concat(meta,ignore_index=True);expected=pd.read_parquet(R/'cells.parquet')
assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid) and len(m)==122157
with np.load(OLD) as z:
 V=z['V'];phi=z['phi'];li=z['li'];di=z['di'];dd=z['dd'];dc=z['dc']
cm=np.load(R.parent/'tahoe_STATE_18drug_3line_20261027/controls_expression.npy').mean(1).astype(float)
assert hashlib.sha256((R/'genes.csv').read_bytes()).hexdigest()==hashlib.sha256((P/'genes.csv').read_bytes()).hexdigest()
oldgroups=pd.read_csv(P/'groups.csv');sums={};truth=[];receipts=[]
for r in G.itertuples():
 gid=int(r.group_id);pair=int(r.pair_id);ix=m.index[m.group_id==gid].to_numpy();ix=ix[np.argsort(m.loc[ix,'group_cell_index'].values)]
 assert len(ix)==r.available_cells and np.array_equal(m.loc[ix,'group_cell_index'].values,np.arange(len(ix)))
 counts=X[ix].toarray().astype('int64')
 # Retain the earlier condition-specific thinning rate and normalization convention.
 old=oldgroups[(oldgroups.plate=='plate6')&(oldgroups.cell_name==r.cell_name)&(oldgroups.drug==r.drug)&(oldgroups.kind=='treated')];assert len(old)==1
 oldgid=int(old.iloc[0].group_id);oldmeta=pd.read_parquet(P/'counts'/f'g{oldgid:02d}_cells.parquet');rate=min(1.,1000/float(np.median(oldmeta.full_umi)))
 rng=np.random.default_rng(202610310000+pair);counts=rng.binomial(counts,rate)
 norm=np.log1p(counts/np.maximum(counts.sum(1),1)[:,None]*10000)
 perm=np.random.default_rng(202610320000+pair).permutation(len(ix));uids=m.loc[ix,'cell_uid'].values[perm]
 z=(norm[perm]-cm[int(r.line_index)])@V.T;sums[f'c{gid}']=np.vstack([np.zeros((1,50)),z.cumsum(0)])
 pd.DataFrame(dict(training_order=np.arange(len(ix)),cell_uid=uids)).to_parquet(R/f'order_{gid:02d}.parquet',index=False)
 vg=oldgroups[(oldgroups.plate=='plate14')&(oldgroups.cell_name==r.cell_name)&(oldgroups.drug==r.drug)&(oldgroups.kind=='treated')];cg=oldgroups[(oldgroups.plate=='plate14')&(oldgroups.cell_name==r.cell_name)&(oldgroups.kind=='control')];assert len(vg)==len(cg)==1
 val=np.load(P/'normalized'/f'g{int(vg.iloc[0].group_id):03d}.npy',mmap_mode='r');ctrl=np.load(P/'normalized'/f'g{int(cg.iloc[0].group_id):03d}.npy',mmap_mode='r')
 truth.append(np.asarray(val[:250],float).mean(0)-np.asarray(ctrl[:750],float).mean(0))
 receipts.append(dict(pair_id=pair,available_cells=int(len(ix)),thinning_rate=rate,training_plate='plate6',validation_plate='plate14',validation_cells=250,order_sha256=hashlib.sha256('|'.join(uids).encode()).hexdigest()))
 print('BUILT',gid,len(ix),flush=True)
np.savez(R/'sufficient_statistics.npz',V=V,phi=phi[G.pair_id.values],truth=np.array(truth),li=G.line_index.values,di=G.drug_index.values,dd=dd,dc=dc,**sums)
(W/'BUILT.json').write_text(json.dumps(dict(cells=len(m),groups=54,training_validation_disjoint_by_plate=True,gene_order_matches_frozen_representation=True,groups_receipts=receipts),indent=2))
