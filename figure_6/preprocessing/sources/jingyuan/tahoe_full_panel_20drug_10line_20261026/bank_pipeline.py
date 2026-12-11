from pathlib import Path
import json,sys,hashlib
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.dataset as ds
from scipy import sparse
from sklearn.decomposition import PCA
W=Path(__file__).resolve().parent;B=W/'bank'
def save(p,o):p.write_text(json.dumps(o,indent=2))
def extract(index):
 out=B/'extracted';out.mkdir(exist_ok=True);done=out/f'{index:02d}.json'
 if done.exists():return
 m=pd.read_parquet(B/'selected_cells.parquet').sort_values('cell_hash')
 hashes=m.cell_hash.to_numpy(dtype=np.uint64);gids=m.group_id.to_numpy(dtype=np.int32);slots=m.group_cell_index.to_numpy(dtype=np.int16);umis=m.tscp_count.to_numpy(dtype=np.int64)
 G=pd.read_csv(W/'groups.csv');rho=G.rho.to_numpy();genes=pd.read_csv(W/'genes.csv');tokens=genes.token_id.to_numpy(dtype=np.int64);lut=np.full(int(tokens.max())+1,-1,dtype=np.int32);lut[tokens]=np.arange(len(tokens))
 matrices=[];metadata=[]
 samplelist=pd.read_csv(W/'sample_lookup.csv')['sample'].unique().tolist()
 filt=ds.field('sample').isin(samplelist)&ds.field('plate').isin(G.plate.unique().tolist())
 rng=np.random.default_rng(2026102601+index)
 for j,path in enumerate(json.loads((W/'shards.json').read_text())[index::32]):
  t=ds.dataset(path).to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=filt)
  if not t.num_rows:continue
  f=t.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pandas().rename(columns={'cell_line_id':'cell_line'}).astype(str)
  h=pd.util.hash_pandas_object(f,index=False).to_numpy(dtype=np.uint64)
  pos=np.searchsorted(hashes,h);safe=np.minimum(pos,len(hashes)-1);keep=(pos<len(hashes))&(hashes[safe]==h)
  rows=np.flatnonzero(keep)
  if not len(rows):continue
  pos=pos[rows];t=t.take(pa.array(rows,type=pa.int64()))
  ga=t['genes'].combine_chunks();va=t['expressions'].combine_chunks();off=ga.offsets.to_numpy().astype(np.int64);assert np.array_equal(off,va.offsets.to_numpy())
  gt=ga.values.to_numpy();val=va.values.to_numpy();assert np.all(gt[off[:-1]]==1) and np.all(val[off[:-1]]==-2)
  biological=np.ones(len(gt),bool);biological[off[:-1]]=False
  assert np.all(val[biological]>=0) and np.allclose(val[biological],np.rint(val[biological]))
  row=np.repeat(np.arange(len(rows)),np.diff(off));full=np.bincount(row[biological],weights=val[biological],minlength=len(rows)).astype(np.int64)
  assert np.array_equal(full,umis[pos])
  mapped=np.full(len(gt),-1,dtype=np.int32);inside=gt<len(lut);mapped[inside]=lut[gt[inside]]
  take=biological&(mapped>=0)&(val>0);rr=row[take];vv=rng.binomial(np.rint(val[take]).astype(np.int64),rho[gids[pos]][rr])
  X=sparse.csr_matrix((vv,(rr,mapped[take])),shape=(len(rows),len(tokens)),dtype=np.float32);X.eliminate_zeros()
  sums=np.asarray(X.sum(1)).ravel();rowid=np.repeat(np.arange(len(rows)),np.diff(X.indptr));X.data=np.log1p(10000*X.data/np.maximum(sums[rowid],1)).astype(np.float32)
  matrices.append(X);metadata.append(pd.DataFrame(dict(cell_hash=h[rows],group_id=gids[pos],slot=slots[pos])))
  if j%20==0:print('extract',index,j,'selected',sum(x.shape[0] for x in matrices),flush=True)
 assert matrices
 X=sparse.vstack(matrices,format='csr');meta=pd.concat(metadata,ignore_index=True);assert meta.cell_hash.is_unique
 sparse.save_npz(out/f'{index:02d}.npz',X);meta.to_parquet(out/f'{index:02d}.parquet',index=False)
 save(done,dict(cells=len(meta),source_shards=len(json.loads((W/'shards.json').read_text())[index::32]),CLS_checked=True,full_UMI_checked=True))
 print('EXTRACT DONE',index,len(meta),flush=True)
def basis():
 if (B/'BASIS.json').exists():return
 G=pd.read_csv(W/'groups.csv');ctrlids=G.loc[G.kind.eq('control'),'group_id'].to_numpy();ctrllook={int(g):i for i,g in enumerate(ctrlids)}
 pilot=pd.read_csv(W/'pilot.csv');pctrl=G[G.kind.eq('control')&G.plate.eq('plate6')&G.cell_name.isin(pilot.cell_name)]
 sums=np.zeros((len(ctrlids),1977));counts=np.zeros(len(ctrlids),int);fit=[]
 for i in range(32):
  assert (B/'extracted'/f'{i:02d}.json').exists()
  m=pd.read_parquet(B/'extracted'/f'{i:02d}.parquet');X=sparse.load_npz(B/'extracted'/f'{i:02d}.npz')
  for gid in np.intersect1d(m.group_id.unique(),ctrlids):
   ix=np.flatnonzero(m.group_id.to_numpy()==gid);k=ctrllook[int(gid)];sums[k]+=np.asarray(X[ix].sum(0)).ravel();counts[k]+=len(ix)
  ix=np.flatnonzero(m.group_id.isin(pctrl.group_id).to_numpy())
  if len(ix):fit.append(X[ix].toarray())
 assert np.all(counts==750)
 p=PCA(n_components=50,svd_solver='randomized',random_state=2026102601)
 p.fit(np.concatenate(fit));assert sum(len(x) for x in fit)==7500
 np.savez(B/'basis.npz',V=p.components_,mu=p.mean_,control_ids=ctrlids,control_means=sums/counts[:,None],variance=p.explained_variance_ratio_)
 save(B/'BASIS.json',dict(PCA_fit_cells=7500,PCA_source='pilot plate6 controls only',controls=len(ctrlids),response_dimensions=50))
def encode(index):
 out=B/'encoded';out.mkdir(exist_ok=True)
 if (out/f'{index:02d}.json').exists():return
 G=pd.read_csv(W/'groups.csv');m=pd.read_parquet(B/'extracted'/f'{index:02d}.parquet');X=sparse.load_npz(B/'extracted'/f'{index:02d}.npz');v=np.load(B/'basis.npz')['V'].astype(np.float32)
 train=(m.slot<750)&m.group_id.isin(G.loc[G.kind=='treated','group_id'])
 z=np.asarray(X[train.to_numpy()]@v.T,dtype=np.float32);m.loc[train,['group_id','slot']].to_parquet(out/f'{index:02d}_train.parquet',index=False);np.save(out/f'{index:02d}_train.npy',z)
 test=(m.slot>=750)&m.group_id.isin(G.loc[G.kind=='treated','group_id']);ix=np.flatnonzero(test)
 agg=sparse.csr_matrix((np.ones(len(ix)),(m.group_id.to_numpy()[ix],np.arange(len(ix)))),shape=(len(G),len(ix)))
 sparse.save_npz(out/f'{index:02d}_test.npz',(agg@X[ix]).tocsr());np.save(out/f'{index:02d}_counts.npy',np.bincount(m.group_id.to_numpy()[ix],minlength=len(G)))
 save(out/f'{index:02d}.json',dict(train_cells=len(z),test_cells=len(ix)))
def merge():
 if (W/'BANK_READY.json').exists():return
 G=pd.read_csv(W/'groups.csv');ng=len(G);basis=np.load(B/'basis.npz');ctrl={int(g):x for g,x in zip(basis['control_ids'],basis['control_means'])}
 ctrlkey={(r.plate,r.cell_name):int(r.group_id) for r in G[G.kind=='control'].itertuples()}
 bank=np.lib.format.open_memmap(B/'train_pc.npy',mode='w+',dtype='float32',shape=(ng,750,50));bank[:]=0
 seen=np.zeros((ng,750),bool);sums=np.zeros((ng,1977));counts=np.zeros(ng,int)
 for i in range(32):
  assert (B/'encoded'/f'{i:02d}.json').exists()
  m=pd.read_parquet(B/'encoded'/f'{i:02d}_train.parquet');z=np.load(B/'encoded'/f'{i:02d}_train.npy')
  gid=m.group_id.to_numpy();slot=m.slot.to_numpy();assert not seen[gid,slot].any();seen[gid,slot]=True;bank[gid,slot]=z
  sums+=sparse.load_npz(B/'encoded'/f'{i:02d}_test.npz').toarray();counts+=np.load(B/'encoded'/f'{i:02d}_counts.npy')
 treated=G[G.kind=='treated'];assert seen[treated.group_id].all() and np.all(counts[treated.group_id]==250)
 means=np.zeros_like(sums);means[treated.group_id]=sums[treated.group_id]/250
 C=np.zeros_like(sums)
 for r in treated.itertuples():C[r.group_id]=ctrl[ctrlkey[r.plate,r.cell_name]]
 Y=means-C
 for r in treated.itertuples():bank[r.group_id]-=(C[r.group_id]@basis['V'].T).astype(np.float32)
 bank.flush()
 np.savez(B/'targets.npz',Y=Y,V=basis['V'],C=C)
 save(W/'BANK_READY.json',dict(conditions=len(treated),sampled_training_cells=len(treated)*750,evaluation_cells=len(treated)*250,disjoint_training_evaluation=True,raw_data_local_sync=False,representation='pilot-controls PCA50',control_policy='matched line and plate;750 fixed cells'))
 print((W/'BANK_READY.json').read_text(),flush=True)
if __name__=='__main__':
 stage=sys.argv[1]
 if stage in ['extract','encode']:globals()[stage](int(sys.argv[2]))
 else:globals()[stage]()
