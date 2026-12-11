from pathlib import Path
import json,sys,time
import numpy as np,pandas as pd
from scipy import sparse
H=Path(__file__).resolve().parent;R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);sys.path.insert(0,str(H));from deg_math import tie_sum,mw_p,bh,selftest
errors=selftest()
B=H.parent;S=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_structured_pilot_seed0_20261120/source');D=S.parent.parent/'structured_batches_pilot_20261120'
oldcfg=json.loads((B/'acquisition_20x80_seed0_20261117/MANIFEST.json').read_text());old=np.load(Path(oldcfg['source'])/'test.npy',mmap_mode='r')
T=pd.read_csv(H/'seed_0/conditions.csv');ids=T.loc[T.eligible,'pair_id'].to_numpy();cmat=np.load(R/'seed_0/controls_expression.npy');cm=cmat.mean(1);sc=np.sort(cmat,axis=1);ties=np.stack([tie_sum(c) for c in sc]);expected=np.load(R/'seed_0/evaluation_means.npy')
held=pd.read_parquet(D/'holdout_uids.parquet');hg={int(j):g for j,g in held.groupby('pair_id')}
parts=[];metas=[]
for i in range(16):parts.append(sparse.load_npz(S/'extracted'/f'chunk_{i:02d}_counts.npz'));metas.append(pd.read_parquet(S/'extracted'/f'chunk_{i:02d}_cells.parquet'))
x=sparse.vstack(parts,format='csr');del parts;m=pd.concat(metas,ignore_index=True);del metas
out=np.lib.format.open_memmap(R/'heldout_250.npy',mode='w+',dtype='float32',shape=(len(ids),250,1977));positions={int(j):i for i,j in enumerate(ids)}
for row in T[T.eligible & T.legacy_pair_id.notna()].itertuples():out[positions[row.pair_id]]=old[int(row.legacy_pair_id)]
for j,g in m.groupby('group_id',sort=True):
 j=int(j)
 if j not in positions:continue
 ix=g.sort_values('group_cell_index').index.to_numpy();rate=min(1.,1000/float(np.median(m.loc[ix,'full_umi'])));arr=np.random.default_rng(202611200000+j).binomial(x[ix].toarray().astype(np.int64),rate);arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32);where={u:k for k,u in enumerate(m.loc[ix,'cell_uid'].to_numpy())};out[positions[j]]=arr[[where[u] for u in hg[j].cell_uid]]
 if j%100==0:print('REFERENCE CELLS',j,flush=True)
out.flush();del x,m
q=[];sig=[];delta=[]
for i,j in enumerate(ids):
 a=np.asarray(out[i]);np.testing.assert_allclose(a.mean(0,dtype=np.float64),expected[j],rtol=0,atol=1e-5)
 line=int(T.loc[T.pair_id.eq(j),'line_index'].iloc[0]);z=a[:128];qq=bh(mw_p(z,sc[line],ties[line]));dd=z.mean(0)-cm[line];q.append(qq);sig.append((qq<.05)&(abs(dd)>=.1));delta.append(dd)
 if i%100==0:print('REFERENCE DE',i,flush=True)
np.savez_compressed(R/'deg_reference.npz',pair_id=ids,q=q,sig=sig,delta=delta)
(R/'REFERENCE_COMPLETE.json').write_text(json.dumps(dict(passed=True,conditions=len(ids),measured_cells_for_DE=128,heldout_cells=250,controls_per_line=750,genes=1977,bh_threshold=.05,absolute_delta_threshold=.1,scipy_selftest_errors=errors,means_match_original=True),indent=2))
print('REFERENCE COMPLETE',flush=True)
