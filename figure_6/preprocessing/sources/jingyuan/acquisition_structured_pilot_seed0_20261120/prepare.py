from pathlib import Path
import os,sys,json,hashlib,shutil
import numpy as np,pandas as pd,pyarrow.dataset as ds,pyarrow as pa
from scipy import sparse
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_structured_pilot_seed0_20261120');D=Path('/n/netscratch/rongma_lab/Lab/jingyuan/structured_batches_pilot_20261120');B=H.parent;A=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_20x80_seed0_20261117');P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/pilot_half_prnet_state_20261117');S=R/'source';Q=B/'structured_batches_pilot_20261120';C=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
def setup():
 for p in [R,S,R/'logs',R/'pools',S/'normalized']:p.mkdir(exist_ok=True,parents=True)
 f=B/'virtual_cell_fresh_start_20261112/frozen_model';checks=json.loads((f/'SHA256SUMS.json').read_text())
 for name,v in checks.items():assert sha(f/name)==v,name
 save(H/'FROZEN_VERIFIED.json',{'entries':len(checks),'all_passed':True,'manifest_sha256':sha(f/'SHA256SUMS.json')})
 for src,dst in [('PARAMETERS.json','PARAMETERS.json'),('policy.py','frozen_policy.py')]:shutil.copy2(f/src,H/dst)
 receipt=json.loads((Q/'GENERATION_RECEIPT.json').read_text());assert json.loads((Q/'MENU_AUDIT.json').read_text())['passed']
 for name,v in receipt['outputs_sha256'].items():assert sha(Q/name)==v
 assert sha(D/'candidate_uid_ledger.parquet')==receipt['ledger_sha256'];assert sha(D/'holdout_uids.parquet')==receipt['holdout_sha256']
 for name in ['conditions.csv','batch_catalog.csv','batch_allocations.csv']:shutil.copy2(Q/name,H/name)
 q=pd.read_csv(H/'conditions.csv').sort_values('pair_id');old=pd.read_csv(A/'source/conditions.csv');mapping=q.dropna(subset=['legacy_pair_id']).set_index('legacy_pair_id').pair_id.to_dict();np.save(R/'pilot_pair_ids.npy',np.array([mapping[int(j)] for j in np.load(P/'pilot_pair_ids.npy')],dtype=np.int64))
 for name in ['genes.csv','shards.json','source_pipeline.py']:shutil.copy2(A/'source'/name,S/name)
 save(S/'config.json',{'extract_chunks':16})
 # Full metadata for NEW eligible pairs; protected sets fixed earlier, not selected from expression.
 new=q[q.eligible&q.legacy_pair_id.isna()];cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'];cells=ds.dataset('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M/metadata/obs_metadata.parquet').to_table(columns=cols,filter=(ds.field('plate')=='plate6')&(ds.field('pass_filter')=='full')&ds.field('cell_name').isin(new.cell_name.unique().tolist())&ds.field('sample').isin(new['sample'].unique().tolist())).to_pandas()
 for k in cols[:-1]:cells[k]=cells[k].astype(str)
 cells=cells.merge(new[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one');cells['cell_uid']=['|'.join(v) for v in cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].itertuples(index=False,name=None)];cells['group_id']=cells.pair_id;cells=cells.sort_values(['pair_id','cell_uid']).reset_index(drop=True);cells['group_cell_index']=cells.groupby('pair_id').cumcount();assert cells.cell_uid.is_unique
 expected=pd.concat([pd.read_parquet(D/'new_candidate_cells.parquet')[['cell_uid']],pd.read_parquet(D/'new_holdout_uids.parquet')[['cell_uid']],pd.read_parquet(D/'new_development_uids.parquet')[['cell_uid']]],ignore_index=True);assert len(cells)==len(expected) and cells.cell_uid.isin(expected.cell_uid).all();cells.to_parquet(S/'cells.parquet',index=False)
 print('Raw extraction metadata ready',len(cells),flush=True)
 # Reuse original controls exactly. Additional controls use checked cached block identities.
 cm=pd.read_parquet(C/'cache/metadata.parquet',columns=['group_id','cell_role','row']);cg=pd.read_csv(C/'groups.csv');cg=cg[cg.kind=='control'];sizes=cm[cm.cell_role.isin(['pilot','acquisition'])|cm.group_id.isin(cg.group_id)].groupby('group_id').size().sort_index();blocks=(sizes+999)//1000;starts=(blocks.cumsum()-blocks).to_dict();storage=np.load(C/'cache/storage_index.npy',mmap_mode='r');Y=np.load(C/'cache/Y.npy',mmap_mode='r');ctrl0=np.load(A/'source/controls_expression.npy',mmap_mode='r');se0=np.load(A/'source/controls_SE.npy',mmap_mode='r');olds=old.drop_duplicates('cell_name').set_index('cell_name').line_index.to_dict();ctrl=[];se=[];aud=[]
 for row in q.drop_duplicates('line_index').sort_values('line_index').itertuples():
  if row.cell_name in olds:
   k=olds[row.cell_name];ctrl.append(np.asarray(ctrl0[k]));se.append(np.asarray(se0[k]));aud.append(dict(cell_name=row.cell_name,source='original20_exact'))
  else:
   gid=int(cg[(cg.plate=='plate6')&(cg.cell_name==row.cell_name)].group_id.iloc[0]);rows=cm[cm.group_id==gid].sort_values('row').row.to_numpy();block=int(starts[gid]);z=np.load(C/'embedding_blocks'/f'b{block:05d}.npy');y=np.asarray(Y[storage[rows]]);assert len(rows)==750 and z.shape==(750,2048) and y.shape==(750,1977);assert np.array_equal(y,np.load(C/'embedding_blocks'/f'b{block:05d}_Y.npy'));assert np.isfinite(z).all() and np.isfinite(y).all() and (np.linalg.norm(z,axis=1)>0).all();ctrl.append(y);se.append(z);aud.append(dict(cell_name=row.cell_name,source='verified_cache',group_id=gid,block=block))
 np.save(R/'controls_expression.npy',np.stack(ctrl));np.save(R/'controls_SE.npy',np.stack(se));save(H/'CONTROLS_VERIFIED.json',aud)
 # Shared fixed chemistry basis, preserve all existing drug vectors bit-for-bit.
 M=B/'tahoe_full_panel_20drug_10line_20261026';sys.path.insert(0,str(M/'bank/pythonlibs'));from rdkit import Chem,DataStructs
 from rdkit.Chem import rdFingerprintGenerator
 dm=pd.read_csv(M/'drugs.csv');lookup={str(v.drug).strip().casefold():v.canonical_smiles for v in dm.itertuples()};basis=np.load(A/'source/chemical_svd.npy');oldchem=np.load(A/'source/chemical.npy');oldnames=old.drop_duplicates('drug').set_index('drug').drug_index.to_dict();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);chem=[]
 for v in q.drop_duplicates('drug_index').sort_values('drug_index').itertuples():
  if v.drug in oldnames:chem.append(oldchem[oldnames[v.drug]])
  else:
   fp=np.zeros(2048);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(Chem.MolFromSmiles(lookup[v.drug.strip().casefold()])),fp);x=fp@basis.T;chem.append((x/np.linalg.norm(x)).astype(np.float32))
 np.save(R/'chemical.npy',np.stack(chem));np.save(R/'line_index.npy',q.line_index.to_numpy());np.save(R/'drug_index.npy',q.drug_index.to_numpy());np.save(R/'initial_counts.npy',q.pilot_cells.to_numpy());np.save(R/'available.npy',q.candidate_cells.to_numpy())
 for model in ['PRnet','STATE']:assert sha(P/model/'convergence/pilot.pt')==receipt['pilot_checkpoint_sha256'][model]
 save(H/'INPUT_SETUP.json',{'passed':True,'new_raw_cells':len(cells),'controls':44,'drugs':94,'holdout_used_for_selection':False})
def extract(i):
 ns={};exec((S/'source_pipeline.py').read_text().split('p=argparse.ArgumentParser')[0],ns);ns['W']=S;pa.set_cpu_count(2);pa.set_io_thread_count(2);ns['extract'](i)
def build():
 parts=[];ms=[]
 for i in range(16):
  v=json.loads((S/'extracted'/f'chunk_{i:02d}.json').read_text());assert v['cells']>0;parts.append(sparse.load_npz(S/'extracted'/f'chunk_{i:02d}_counts.npz'));ms.append(pd.read_parquet(S/'extracted'/f'chunk_{i:02d}_cells.parquet'))
 x=sparse.vstack(parts,format='csr');del parts;m=pd.concat(ms,ignore_index=True);del ms;expected=pd.read_parquet(S/'cells.parquet',columns=['cell_uid']);assert m.cell_uid.is_unique and len(m)==len(expected) and m.cell_uid.isin(expected.cell_uid).all()
 pool=pd.read_parquet(D/'candidate_uid_ledger.parquet');held=pd.read_parquet(D/'holdout_uids.parquet');assert not pool.cell_uid.isin(held.cell_uid).any();q=pd.read_csv(H/'conditions.csv').sort_values('pair_id');means=np.zeros((len(q),1977),dtype=np.float64);oldmeans=np.load(A/'evaluation_means.npy');oldpools=json.loads((A/'pools.json').read_text());pools=[];neworders={};pg={int(j):v for j,v in pool.groupby('pair_id')};hg={int(j):v for j,v in held.groupby('pair_id')}
 for j,g in m.groupby('group_id',sort=True):
  ix=g.sort_values('group_cell_index').index.to_numpy();rate=min(1.,1000/float(np.median(m.loc[ix,'full_umi'])));arr=np.random.default_rng(202611200000+int(j)).binomial(x[ix].toarray().astype(np.int64),rate);arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32);uid=m.loc[ix,'cell_uid'].to_numpy();where={u:k for k,u in enumerate(uid)};means[j]=arr[[where[u] for u in hg[j].cell_uid]].mean(0,dtype=np.float64);tr=pg[j].sort_values('cell_uid');rows=np.array([where[u] for u in tr.cell_uid]);np.save(S/'normalized'/f'p{j:04d}.npy',arr[rows]);neworders[j]=dict(zip(tr.cell_uid,np.arange(len(tr))));assert np.isfinite(arr).all()
  if j%100==0:print('NORMALIZED',j,flush=True)
 del x
 for row in q.itertuples():
  j=row.pair_id
  if row.eligible:
   g=pg[j].sort_values('cell_uid');perm=np.random.default_rng(np.random.SeedSequence([20261120,0,j])).permutation(len(g));g=g.iloc[perm]
   if np.isfinite(row.legacy_pair_id):
    k=int(row.legacy_pair_id);path=oldpools[k]['path'];sr=g.source_row.to_numpy();means[j]=oldmeans[k]
   else:path=str(S/'normalized'/f'p{j:04d}.npy');sr=np.array([neworders[j][u] for u in g.cell_uid])
   np.save(R/'pools'/f'p{j:04d}.npy',sr);g[['pair_id','cell_uid']].to_parquet(R/'pools'/f'p{j:04d}_uids.parquet',index=False);assert len(sr)==row.candidate_cells;assert np.load(path,mmap_mode='r').shape[1]==1977
  else:path='';sr=np.array([],dtype=np.int64);np.save(R/'pools'/f'p{j:04d}.npy',sr)
  pools.append(dict(pair_id=j,path=path,cells=len(sr),order_file=str(R/'pools'/f'p{j:04d}.npy')))
 save(R/'pools.json',pools);np.save(R/'evaluation_means.npy',means);save(H/'DATA_READY.json',dict(passed=True,candidate_cells=len(pool),evaluation_cells=len(held),eligible_pairs=int(q.eligible.sum()),genes=1977,no_holdout_tuning=True,pools_sha256=sha(R/'pools.json'),evaluation_sha256=sha(R/'evaluation_means.npy')))
 print('DATA READY',flush=True)
if __name__=='__main__':
 stage=sys.argv[1]
 if stage=='extract':extract(int(os.environ.get('SLURM_ARRAY_TASK_ID',0)))
 else:globals()[stage]()
