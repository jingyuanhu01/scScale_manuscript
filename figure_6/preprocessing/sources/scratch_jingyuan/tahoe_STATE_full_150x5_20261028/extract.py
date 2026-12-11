from pathlib import Path
import json,time,sys,hashlib
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.dataset as ds
from scipy import sparse
W=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028');S=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026');A=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_protocol_v27_parallel_20261027_v1/data')
def save(p,d):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def seed(*parts):return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8],'little')
worker=int(sys.argv[1]);workers=4;pa.set_cpu_count(1);pa.set_io_thread_count(1);ready=json.loads((W/'METADATA_READY.json').read_text());assert ready['all_treated_cells_5uM']
m=ds.dataset(ready['files'],format='parquet').to_table(columns=['cell_hash','group_id','tscp_count','row','cell_role']).to_pandas().sort_values('cell_hash');hashes=m.cell_hash.to_numpy();gids=m.group_id.to_numpy();umis=m.tscp_count.to_numpy();ids=m.row.to_numpy();roles=m.cell_role.to_numpy();del m
G=pd.read_csv(W/'groups.csv').set_index('group_id');rho=G.rho.to_dict();genes=pd.read_csv(A/'SE_GENE_VOCABULARY.csv');tokens=genes.token_id.to_numpy(int);lut=np.full(tokens.max()+1,-1,np.int32);lut[tokens]=np.arange(len(tokens));og=pd.read_csv(S/'genes.csv');cols=lut[og.token_id.to_numpy(int)];assert len(cols)==1977 and (cols>=0).all()
lookup=pd.read_csv(W/'dose_correct_sample_lookup.csv');filt=ds.field('plate').isin(lookup.plate.unique().tolist())&ds.field('sample').isin(lookup['sample'].unique().tolist())
shards=json.loads((S/'shards.json').read_text());out=W/'raw';out.mkdir(exist_ok=True);started=time.monotonic();total=0
for index in range(worker,len(shards),workers):
 done=out/f'source_{index:04d}.json'
 if done.exists():total+=json.loads(done.read_text())['cells'];continue
 parts=[];count=0
 for bi,batch in enumerate(ds.dataset(shards[index]).to_batches(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=filt,batch_size=4096)):
  t=pa.Table.from_batches([batch]);m=t.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pandas().rename(columns={'cell_line_id':'cell_line'}).astype(str);h=pd.util.hash_pandas_object(m,index=False).to_numpy(np.uint64);pos=np.searchsorted(hashes,h);safe=np.minimum(pos,len(hashes)-1);keep=(pos<len(hashes))&(hashes[safe]==h);ix=np.flatnonzero(keep)
  if not len(ix):continue
  pos=pos[ix];uids=m.iloc[ix].agg('|'.join,axis=1).tolist();t=t.take(pa.array(ix));ga=t['genes'].combine_chunks();va=t['expressions'].combine_chunks();off=ga.offsets.to_numpy().astype(np.int64);assert np.array_equal(off,va.offsets.to_numpy());gt=ga.values.to_numpy();values=va.values.to_numpy();assert (gt[off[:-1]]==1).all() and (values[off[:-1]]==-2).all();bio=np.ones(len(gt),bool);bio[off[:-1]]=False;rr=np.repeat(np.arange(len(ix)),np.diff(off));full=np.bincount(rr[bio],weights=values[bio],minlength=len(ix)).astype(np.int64);assert np.array_equal(full,umis[pos]);take=bio&(values>0);assert gt[take].max()<len(lut) and (lut[gt[take]]>=0).all();assert np.allclose(values[take],np.rint(values[take]));raw=sparse.csr_matrix((values[take].astype(np.int32),(rr[take],lut[gt[take]])),shape=(len(ix),len(tokens)))
  panel=raw[:,cols].toarray();target=np.empty(panel.shape,np.float32)
  for j,u in enumerate(uids):
   th=np.random.default_rng(seed('PANEL_UID_THIN',u)).binomial(panel[j],rho[int(gids[pos[j]])]);target[j]=np.log1p(10000*th/max(int(th.sum()),1))
  name=f's{index:04d}_b{bi:04d}';chunk=out/name;chunk.mkdir(exist_ok=True);np.save(chunk/'GENE_TARGETS.npy',target);need=roles[pos]!='evaluation';sparse.save_npz(chunk/'SE_COUNTS.npz',raw[need]);np.save(chunk/'SE_ROWS.npy',np.flatnonzero(need));pd.DataFrame(dict(row=ids[pos],cell_hash=hashes[pos],group_id=gids[pos],cell_role=roles[pos],cell_uid=uids)).to_parquet(chunk/'UIDS.parquet',index=False);save(chunk/'COMPLETE.json',dict(cells=len(ix),SE_cells=int(need.sum()),source=shards[index],full_UMI_verified=True,genes=1977));parts.append(name);count+=len(ix)
 save(done,dict(parts=parts,cells=count));total+=count;save(out/f'progress_{worker}.json',dict(worker=worker,source=index,cells=total,elapsed=time.monotonic()-started));print('EXTRACT',worker,index,count,total,flush=True)
save(out/f'worker_{worker}.json',dict(status='COMPLETE',cells=total,elapsed=time.monotonic()-started))
