import json,fcntl,torch
from dataclasses import dataclass
import numpy as np,pandas as pd
from scipy import sparse
from common import ROOT,ASSETS,seed,save
class MappedArray:
 def __init__(self,values,index):self.values=values;self.index=index
 def __getitem__(self,rows):return self.values[self.index[rows]]
@dataclass
class CellSet:
 target:np.ndarray
 control:np.ndarray
 latest:bool=False
class Data:
 def __init__(self):
  self.path=ROOT/'cache';self.meta=pd.read_parquet(self.path/'metadata.parquet');self.gid=self.meta.group_id.to_numpy(np.int32);self.roles=self.meta.cell_role.to_numpy();self.info=pd.read_csv(ROOT/'groups.csv').set_index('group_id');self.N=len(self.meta);self.line=self.info.cell_name.to_dict();self.drug=self.info.drug.to_dict();self.kernel_cache=None
  self.storage_index=np.load(self.path/'storage_index.npy',mmap_mode='r');self.y=MappedArray(np.load(self.path/'Y.npy',mmap_mode='r'),self.storage_index);self.uid=pd.read_parquet(self.path/'uids.parquet').cell_uid.to_numpy();self.ptr=np.load(self.path/'indptr.npy',mmap_mode='r');self.idx=np.load(self.path/'indices.npy',mmap_mode='r');self.val=np.load(self.path/'counts.npy',mmap_mode='r');self.n_genes=len(pd.read_csv(ASSETS/'data/SE_GENE_VOCABULARY.csv'))
  self.rows={int(g):c.row.to_numpy(np.int64) for g,c in self.meta.groupby('group_id',sort=True)}
  self.ctrl={};self.control_for={}
  for g in self.info.index[self.info.kind.eq('control')]:
   i=self.info.loc[g];self.ctrl[(i.plate,i.cell_name)]=int(g)
  self.train={};self.pilot={};self.test={};self.fixed_ctrl={};self.chem={}
  names=json.loads((ASSETS/'data/DRUG_NAMES.json').read_text());drugs=np.load(ASSETS/'data/DRUG_VECTORS.npy');di={n:i for i,n in enumerate(names)}
  for g,i in self.info.iterrows():
   g=int(g)
   if i.kind=='control':continue
   self.control_for[g]=self.ctrl[(i.plate,i.cell_name)];rr=self.rows[self.control_for[g]];assert len(rr)==750
   self.fixed_ctrl[g]=np.random.default_rng(seed('FULL_FIXED_CTRL',g)).choice(rr,128,replace=False)
   self.chem[g]=drugs[di[i.drug]]
   rows=self.rows[g];tr=rows[np.isin(self.roles[rows],['pilot','acquisition'])]
   if len(tr):self.train[g]=np.random.default_rng(seed('FULL_TRAIN_CELL_ORDER',g)).permutation(tr)
   if i.state_role=='pilot':self.pilot[g]=self.train[g]
   if i.state_role!='acquisition':self.test[g]=rows[self.roles[rows]=='evaluation'];assert len(self.test[g])==250
  assert sum(map(len,self.pilot.values()))==1998239 and len(self.test)==7384 and len(self.train)==3922
  from embedding_store import EmbeddingStore,View
  self.store=EmbeddingStore(self.N,self.train,{g:self.rows[g] for g in self.ctrl.values()});self.z=View(self.store);self.encoded=View(self.store,True)
  self.encoder=None
 def native(self,rows):
  rows=self.storage_index[rows]
  lengths=self.ptr[rows+1]-self.ptr[rows];p=np.r_[0,np.cumsum(lengths)];ix=np.empty(p[-1],np.int32);v=np.empty(p[-1],np.float32)
  for j,r in enumerate(rows):ix[p[j]:p[j+1]]=self.idx[self.ptr[r]:self.ptr[r+1]];v[p[j]:p[j+1]]=self.val[self.ptr[r]:self.ptr[r+1]]
  return sparse.csr_matrix((v,ix,p),shape=(len(rows),self.n_genes))
 def ensure(self,rows):
  rows=np.asarray(rows,np.int64);assert not (self.roles[rows]=='evaluation').any()
  from se_encoder import load,encode_rows
  lockdir=ROOT/'encoding_locks';lockdir.mkdir(exist_ok=True)
  for block in np.unique(self.store.row_block[rows]):
   assert block>=0
   if self.store.path(block).exists():continue
   with open(lockdir/f'block_{int(block)}.lock','a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    if self.store.path(block).exists():continue
    rr=self.store.blocks[int(block)];values=np.array(self.store.base[rr],copy=True);missing=np.flatnonzero(self.store.base_mask[rr]==0)
    if len(missing) and self.encoder is None:
     with torch.random.fork_rng(devices=[torch.cuda.current_device()]):self.encoder=load()[:2]
    for start in range(0,len(missing),256):
     ix=missing[start:start+256];part=rr[ix];ns=np.random.get_state()
     with torch.random.fork_rng(devices=[torch.cuda.current_device()]):a=encode_rows(*self.encoder,self.native(part),self.uid[part].tolist())
     np.random.set_state(ns);assert np.isfinite(a).all();values[ix]=a
    assert np.isfinite(values).all();self.store.publish(int(block),values,self.y[rr])
 def cell_set(self,rows,rng,latest=False):
  rows=np.asarray(rows,np.int64);g=int(self.gid[rows[0]]);assert (self.gid[rows]==g).all() and not (self.roles[rows]=='evaluation').any()
  return CellSet(rows,rng.choice(self.rows[self.control_for[g]],len(rows),replace=True),latest)
 def arrays(self,sets):
  for s in sets:
   assert self.encoded[s.control].all() and self.encoded[s.target].all();g=int(self.gid[s.target[0]])
   yield np.asarray(self.z[s.control]),self.chem[g],np.asarray(self.z[s.target]),self.store.read_y(s.target)
 def replay(self,counts,rng,n=8):
  ids=np.array([g for g,c in counts.items() if c]);pr=np.array([counts[g] for g in ids],float);pr/=pr.sum()
  return [self.cell_set(rng.choice(self.train[int(g)][:counts[int(g)]],128,replace=True),rng) for g in rng.choice(ids,n,p=pr)]
 def epoch(self,epoch):
  rng=np.random.default_rng(seed('FULL_EXACT_EPOCH',epoch));ids=rng.permutation(sorted(self.pilot));stream=np.concatenate([rng.permutation(self.pilot[g]) for g in ids]);assert len(stream)==1998239
  for start in range(0,len(stream),1024):
   rr=stream[start:start+1024];labels=self.gid[rr];result=[]
   for g in dict.fromkeys(labels.tolist()):
    gr=rr[labels==g];result.extend(gr[j:j+128] for j in range(0,len(gr),128))
   yield result
