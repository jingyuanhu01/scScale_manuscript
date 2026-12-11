from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from scipy import sparse
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_matched_stratified_20261027');P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_pilot/expanded_20x20_20261025');S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1');F=W.parent/'tahoe_full_panel_20drug_10line_20261026';cfg=json.loads((W/'PANEL.json').read_text());N=cfg['n_pairs'];C=pd.read_csv(W/'conditions.csv')
def extract(part):
 import pyarrow as pa,pyarrow.dataset as ds
 cells=pd.read_parquet(R/'new_cells.parquet');keys=cells.set_index('cell_uid').to_dict('index');vocab=pd.read_csv(W/'SE_GENE_VOCABULARY.csv');genes=pd.read_csv(W/'genes.csv');tokens=vocab.token_id.to_numpy(int);lut=np.full(tokens.max()+1,-1,dtype=int);lut[tokens]=np.arange(len(tokens));gidx=np.array([int(np.flatnonzero(tokens==t)[0]) for t in genes.token_id]);xs=[];met=[];raws=[];rmeta=[]
 filt=(ds.field('plate')=='plate6')&ds.field('sample').isin(cells['sample'].unique().tolist())&ds.field('cell_line_id').isin(cells.cell_line.unique().tolist())
 for k,entry in enumerate(json.loads((W/'raw_shards.json').read_text())[part::4]):
  t=ds.dataset(entry['path']).to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=filt)
  m=t.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pydict();uids=['|'.join(x) for x in zip(m['plate'],m['sample'],m['BARCODE_SUB_LIB_ID'],m['cell_line_id'])];ix=[i for i,u in enumerate(uids) if u in keys]
  if not ix:continue
  uids=[uids[i] for i in ix];t=t.take(pa.array(ix,type=pa.int64()));ga=t['genes'].combine_chunks();va=t['expressions'].combine_chunks();off=ga.offsets.to_numpy();gt=ga.values.to_numpy();v=va.values.to_numpy();assert np.array_equal(off,va.offsets.to_numpy());assert np.all(gt[off[:-1]]==1) and np.all(v[off[:-1]]==-2)
  bio=np.ones(len(v),bool);bio[off[:-1]]=False;rr=np.repeat(np.arange(len(uids)),np.diff(off));full=np.bincount(rr[bio],weights=v[bio],minlength=len(uids));assert np.array_equal(full,[keys[u]['tscp_count'] for u in uids]);take=bio&(v>0);assert np.all(lut[gt[take]]>=0)
  x=sparse.csr_matrix((np.rint(v[take]).astype(np.int32),(rr[take],lut[gt[take]])),shape=(len(uids),len(tokens)));p=x[:,gidx].toarray()
  for j,u in enumerate(uids):
   rng=np.random.default_rng(int(hashlib.sha256(u.encode()).hexdigest()[:16],16));p[j]=rng.binomial(p[j],keys[u]['rho'])
  p=np.log1p(p/np.maximum(p.sum(1,keepdims=True),1)*10000).astype('float32');xs.append(sparse.csr_matrix(p));met.extend(dict(cell_uid=u,pair_id=keys[u]['pair_id'],slot=keys[u]['slot']) for u in uids)
  ic=[j for j,u in enumerate(uids) if keys[u]['pair_id']>=N]
  if ic:raws.append(x[ic]);rmeta.extend(dict(cell_uid=uids[j],pair_id=keys[uids[j]]['pair_id'],slot=keys[uids[j]]['slot']) for j in ic)
  if k%20==0:print('part',part,'shard',k,'rows',len(met),flush=True)
 sparse.save_npz(R/f'part{part}.npz',sparse.vstack(xs));pd.DataFrame(met).to_parquet(R/f'part{part}.parquet',index=False)
 sparse.save_npz(R/f'rawpart{part}.npz',sparse.vstack(raws));pd.DataFrame(rmeta).to_parquet(R/f'rawpart{part}.parquet',index=False);(R/f'part{part}.json').write_text(json.dumps(dict(rows=len(met),raw_controls=len(rmeta))))
def assemble():
 rows=pd.concat([pd.read_parquet(R/f'part{i}.parquet') for i in range(4)],ignore_index=True);x=sparse.vstack([sparse.load_npz(R/f'part{i}.npz') for i in range(4)],format='csr');expected=pd.read_parquet(R/'new_cells.parquet');assert rows.cell_uid.is_unique and set(rows.cell_uid)==set(expected.cell_uid)
 test=np.lib.format.open_memmap(R/'test.npy',mode='w+',dtype='float32',shape=(N,250,1977));tr=np.load(W/'test_rows.npy');oldtrain=np.load('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_small_STATE_6x6_20x20_20261027/train.npy',mmap_mode='r')
 for i in range(400):test[i]=oldtrain[i,tr[i]]
 ctrl=np.empty((25,750,1977),dtype='float32');groups=pd.read_csv(P/'groups.csv');oldctrl=groups[(groups.plate=='plate6')&(groups.kind=='control')].set_index('cell_name')
 se=np.lib.format.open_memmap(R/'controls_SE.npy',mode='w+',dtype='float32',shape=(25,750,2048))
 for i,line in enumerate(cfg['training_lines']):
  gid=int(oldctrl.loc[line,'group_id']);control_order=pd.read_parquet(S/'plan/SE_CONTROL_UIDS.parquet');source_rows=control_order[control_order.group_id==gid].sort_values('order').group_cell_index.to_numpy()[:750];ctrl[i]=np.load(P/'normalized'/f'g{gid:03d}.npy')[source_rows];se[i]=np.load(S/'se_controls'/f'g{gid}.npy')[:750]
 for gid,g in rows.groupby('pair_id'):
  g=g.sort_values('slot');a=x[g.index].toarray()
  if gid<N:assert len(a)==250;test[int(gid)]=a
  else:
   assert len(a)==750
   line=expected.loc[expected.pair_id==gid,'cell_name'].iloc[0];dest=20+cfg['new_lines'].index(line);ctrl[dest]=a
 test.flush();se.flush();np.save(R/'controls_expression.npy',ctrl)
 raw=sparse.vstack([sparse.load_npz(R/f'rawpart{i}.npz') for i in range(4)],format='csr');rm=pd.concat([pd.read_parquet(R/f'rawpart{i}.parquet') for i in range(4)],ignore_index=True)
 for gid,g in rm.groupby('pair_id'):
  g=g.sort_values('slot');sparse.save_npz(R/f'raw_control_{int(gid)-N}.npz',raw[g.index]);g.to_csv(R/f'raw_control_{int(gid)-N}.csv',index=False)
 sys.path.insert(0,str(F/'bank/pythonlibs'));from rdkit import Chem,DataStructs;from rdkit.Chem import rdFingerprintGenerator
 meta=pd.read_csv(F/'drugs.csv').set_index('drug');svd=np.load(W/'chemical_svd.npy');gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);chem=[]
 for drug in cfg['training_drugs']+cfg['new_drugs']:
  mol=Chem.MolFromSmiles(meta.loc[drug,'canonical_smiles']);assert mol is not None;v=np.zeros(2048);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),v);z=v@svd.T;chem.append(z/max(np.linalg.norm(z),1e-12))
 np.save(W/'chemical.npy',np.array(chem,dtype='float32'));(W/'EXPRESSION_READY.json').write_text(json.dumps(dict(test_pairs=N,cell_manifest_verified=True,full_UMI_checked=True)))
def encode():
 import importlib
 sys.path.insert(0,'/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/tahoe_STATE_SE600M_20x10_20261026');sys.path.insert(0,str(S/'runtime_overlay'));import se_encoder
 model,collator,cfgSE=se_encoder.load();se=np.load(R/'controls_SE.npy',mmap_mode='r+')
 for i in range(5):
  x=sparse.load_npz(R/f'raw_control_{i}.npz');uids=pd.read_csv(R/f'raw_control_{i}.csv').cell_uid.tolist();lookup=pd.read_csv(W/'lookup.csv');line=lookup.loc[lookup.pair_id==N+i,'cell_name'].iloc[0];dest=20+cfg['new_lines'].index(line);se[dest]=se_encoder.encode_rows(model,collator,x,uids);se.flush();print('SE completed',i,flush=True)
 assert np.isfinite(se).all();(W/'SE_READY.json').write_text(json.dumps(dict(status='COMPLETE',new_lines=5,cells_per_line=750,source_assets=str(S/'ASSETS_VERIFIED.json'))))
if __name__=='__main__':
 if sys.argv[1]=='extract':extract(int(sys.argv[2]))
 else:globals()[sys.argv[1]]()
