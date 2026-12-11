"""Exact UID coverage audit and out-of-core native counts/targets; CPU only."""
import json,time,concurrent.futures
import numpy as np,pandas as pd,pyarrow.dataset as ds
from scipy import sparse
from common import ROOT as W,ASSETS,save
start=time.monotonic();r=json.loads((W/'METADATA_READY.json').read_text());N=r['unique_cells'];out=W/'cache';out.mkdir(exist_ok=True)
assert all((W/'raw'/f'worker_{j}.json').exists() for j in range(4))
m=ds.dataset(r['files'],format='parquet').to_table().to_pandas().sort_values('row');assert np.array_equal(m.row,np.arange(N));m.to_parquet(out/'metadata.parquet',index=False)
chunks=sorted((W/'raw').glob('s*_b*/COMPLETE.json'));seen=np.zeros(N,np.uint8);length=np.zeros(N,np.int64);storage=np.empty(N,np.int64);chunk_offsets=[];offset=0
def audit_chunk(p):
 d=p.parent;t=pd.read_parquet(d/'UIDS.parquet');sr=np.load(d/'SE_ROWS.npy')
 with np.load(d/'SE_COUNTS.npz') as z:diff=np.diff(z['indptr']);shape=z['shape']
 assert len(diff)==len(sr) and int(shape[0])==len(sr)
 assert np.array_equal(sr,np.flatnonzero(t.cell_role.to_numpy()!='evaluation'))
 return t,sr,diff
hashes=m.cell_hash.to_numpy()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for start_chunk in range(0,len(chunks),100):
  for t,sr,diff in pool.map(audit_chunk,chunks[start_chunk:start_chunk+100]):
   rows=t.row.to_numpy();assert (seen[rows]==0).all();seen[rows]=1;assert np.array_equal(hashes[rows],t.cell_hash.to_numpy());storage[rows]=np.arange(offset,offset+len(rows));length[offset+sr]=diff;chunk_offsets.append(offset);offset+=len(rows)
  print('AUDIT',min(start_chunk+100,len(chunks)),len(chunks),flush=True)
assert seen.all() and offset==N;np.save(out/'storage_index.npy',storage);ptr=np.lib.format.open_memmap(out/'indptr.npy',mode='w+',dtype=np.int64,shape=(N+1,));ptr[0]=0;np.cumsum(length,out=ptr[1:]);nnz=int(ptr[-1]);ptr.flush()
idx=np.lib.format.open_memmap(out/'indices.npy',mode='w+',dtype=np.int32,shape=(nnz,));val=np.lib.format.open_memmap(out/'counts.npy',mode='w+',dtype=np.int32,shape=(nnz,));y=np.lib.format.open_memmap(out/'Y.npy',mode='w+',dtype=np.float32,shape=(N,1977));uid=['']*N
def pack_chunk(item):
 p,offset=item;d=p.parent;t=pd.read_parquet(d/'UIDS.parquet');rows=t.row.to_numpy();a=np.load(d/'GENE_TARGETS.npy');assert a.shape==(len(rows),1977) and np.isfinite(a).all();y[offset:offset+len(rows)]=a
 for row,u in zip(rows,t.cell_uid):uid[row]=u
 x=sparse.load_npz(d/'SE_COUNTS.npz');sr=np.load(d/'SE_ROWS.npy')
 sl=slice(ptr[offset],ptr[offset+len(rows)]);assert sl.stop-sl.start==len(x.data);idx[sl]=x.indices;val[sl]=x.data
 return len(rows)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for start_chunk in range(0,len(chunks),100):
  list(pool.map(pack_chunk,zip(chunks[start_chunk:start_chunk+100],chunk_offsets[start_chunk:start_chunk+100])));print('PACK',min(start_chunk+100,len(chunks)),len(chunks),flush=True)
y.flush();idx.flush();val.flush();pd.DataFrame({'cell_uid':uid}).to_parquet(out/'uids.parquet',index=False)
z=np.lib.format.open_memmap(out/'Z.npy',mode='w+',dtype=np.float32,shape=(N,2048));encoded=np.lib.format.open_memmap(out/'encoded.npy',mode='w+',dtype=np.uint8,shape=(N,));encoded[:]=0
# Frozen native embeddings can be reused by exact UID, independently of target thinning.
old=pd.read_parquet(ASSETS/'plan/PILOT_UIDS.parquet',columns=['cell_hash','cell_uid','row']);old=old.rename(columns={'row':'old_row'});join=m[['row','cell_hash','cell_role']].merge(old,on='cell_hash');join=join[join.cell_role.ne('evaluation')]
oz=np.load(ASSETS/'data/PILOT_SE.npy',mmap_mode='r');reused=0
for j in range(0,len(join),4096):
 c=join.iloc[j:j+4096];rr=c.row.to_numpy();assert all(uid[int(k)]==u for k,u in zip(rr,c.cell_uid));a=oz[c.old_row.to_numpy()];assert np.isfinite(a).all();z[rr]=a;encoded[rr]=1;reused+=len(c)
z.flush();encoded.flush();save(W/'RAW_READY.json',dict(status='PASS_EXACT_UID_NATIVE_COUNTS_AND_TARGETS',cells=N,native_nnz=nnz,SE_reused=reused,source_chunks=len(chunks),seconds=time.monotonic()-start))
print('PACK_COMPLETE',N,'SE_REUSED',reused,flush=True)
