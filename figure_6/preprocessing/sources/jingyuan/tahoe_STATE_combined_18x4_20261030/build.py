from pathlib import Path
import json,hashlib,shutil
import numpy as np,pandas as pd
from scipy import sparse
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/W.name;P=R.parent/'tahoe_pilot/expanded_20x20_20261025';S=W.parent/'tahoe_STATE_18drug_3line_20261027';G=pd.read_csv(W/'groups.csv');parts=[];meta=[]
for i in range(16):
 a=R/'extracted'/f'chunk_{i:02d}.json';r=json.loads(a.read_text())
 if r['cells']:parts.append(sparse.load_npz(R/'extracted'/f'chunk_{i:02d}_counts.npz'));meta.append(pd.read_parquet(R/'extracted'/f'chunk_{i:02d}_cells.parquet'))
X=sparse.vstack(parts,format='csr');m=pd.concat(meta,ignore_index=True);del parts,meta
expected=pd.read_parquet(R/'cells.parquet');assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
oldgroups=pd.read_csv(P/'groups.csv');(R/'normalized').mkdir(exist_ok=True);(R/'orders').mkdir(exist_ok=True);vals={};receipts=[]
for row in G.itertuples():
 pair=int(row.pair_id);ix=m.index[m.group_id==pair].to_numpy();ix=ix[np.argsort(m.loc[ix,'group_cell_index'].values)]
 og=oldgroups[(oldgroups.plate=='plate6')&(oldgroups.cell_name==row.cell_name)&(oldgroups.drug==row.drug)&(oldgroups.kind=='treated')];assert len(og)==1;gid=int(og.iloc[0].group_id)
 oldmeta=pd.read_parquet(P/'counts'/f'g{gid:02d}_cells.parquet');rate=min(1.,1000/float(np.median(oldmeta.full_umi)))
 arr=X[ix].toarray().astype(np.int64);arr=np.random.default_rng(202611010000+pair).binomial(arr,rate);arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32)
 perm=np.random.default_rng(202611020000+pair).permutation(len(ix));arr=arr[perm];uids=m.loc[ix,'cell_uid'].values[perm];nv=250 if row.pilot else 0
 if nv:vals[str(pair)]=arr[:nv].mean(0)
 np.save(R/'normalized'/f'p{pair:03d}.npy',arr[nv:]);pd.DataFrame({'cell_uid':uids,'role':['calibration_validation']*nv+['training']*(len(ix)-nv),'array_row':list(range(nv))+list(range(len(ix)-nv))}).to_parquet(R/'orders'/f'p{pair:03d}.parquet',index=False)
 receipts.append({'pair_id':pair,'training_cells':len(ix)-nv,'validation_cells':nv,'thinning_rate':rate,'uid_order_sha256':hashlib.sha256('|'.join(uids).encode()).hexdigest()})
 print('BUILT',pair,len(ix)-nv,flush=True)
np.savez(R/'calibration_truth.npz',**vals)
for name in ['controls_SE.npy','controls_expression.npy','test.npy']:
 target=R/name;source=R.parent/'tahoe_STATE_18drug_3line_20261027'/name
 if not target.exists():target.symlink_to(source)
for name in ['chemical.npy','chemical_svd.npy']:shutil.copy2(S/name,W/name)
# Six line-pair burn-ins cover all four pilot lines; drug subsets are fixed before gains exist.
import itertools
T=pd.read_csv(W/'conditions.csv');T=T[T.pilot];drugnames=sorted(T.drug.unique());panels=[]
for panel,lines in enumerate(itertools.combinations(sorted(T.cell_name.unique()),2)):
 drugs=np.random.default_rng(202611030000+panel).choice(drugnames,13,replace=False).tolist();ids=T.loc[T.cell_name.isin(lines)&T.drug.isin(drugs),'pair_id'].tolist();assert len(ids)==26
 panels.append({'panel':panel,'lines':list(lines),'drugs':drugs,'burnin_ids':ids,'online_ids':T.loc[~T.pair_id.isin(ids),'pair_id'].tolist(),'orders':2})
(W/'PANELS.json').write_text(json.dumps(panels,indent=2))
receipt={'groups':len(receipts),'training_cells':sum(r['training_cells'] for r in receipts),'calibration_validation_cells':sum(r['validation_cells'] for r in receipts),'all_uids_reconciled':True,'protected_test_cells_excluded':True,'receipts':receipts}
(W/'BUILT.json').write_text(json.dumps(receipt,indent=2));print('COMPLETE',receipt['training_cells'],flush=True)
