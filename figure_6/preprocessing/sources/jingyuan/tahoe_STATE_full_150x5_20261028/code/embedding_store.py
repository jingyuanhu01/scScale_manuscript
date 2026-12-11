"""Immutable 1,000-cell block files; safe across independent GPU nodes."""
from collections import OrderedDict
import numpy as np
from common import ROOT
class EmbeddingStore:
 def __init__(self,n,train,controls):
  self.root=ROOT/'embedding_blocks';self.root.mkdir(exist_ok=True);self.base=np.load(ROOT/'cache/Z.npy',mmap_mode='r');self.base_mask=np.load(ROOT/'cache/encoded.npy',mmap_mode='r');self.cache=OrderedDict();self.ycache=OrderedDict();self.blocks=[];self.row_block=np.full(n,-1,np.int32);self.row_offset=np.full(n,-1,np.int32)
  for g,rows in sorted({**train,**controls}.items()):
   for start in range(0,len(rows),1000):
    rr=rows[start:start+1000];b=len(self.blocks);self.blocks.append(rr);self.row_block[rr]=b;self.row_offset[rr]=np.arange(len(rr))
 def path(self,b):return self.root/f'b{int(b):05d}.npy'
 def get(self,b):
  b=int(b)
  if b not in self.cache:self.cache[b]=np.load(self.path(b),mmap_mode='r')
  self.cache.move_to_end(b)
  while len(self.cache)>64:self.cache.popitem(last=False)
  return self.cache[b]
 def ypath(self,b):return self.root/f'b{int(b):05d}_Y.npy'
 def read_y(self,rows):
  rows=np.asarray(rows,np.int64);out=np.empty((len(rows),1977),np.float32)
  for b in np.unique(self.row_block[rows]):
   b=int(b);assert b>=0;ix=np.flatnonzero(self.row_block[rows]==b)
   if b not in self.ycache:self.ycache[b]=np.load(self.ypath(b),mmap_mode='r')
   self.ycache.move_to_end(b)
   while len(self.ycache)>64:self.ycache.popitem(last=False)
   out[ix]=self.ycache[b][self.row_offset[rows[ix]]]
  return out
 def publish(self,b,z,y=None):
  if y is not None:
   yp=self.ypath(b);yt=yp.with_suffix('.tmp.npy');np.save(yt,y);yt.replace(yp)
  path=self.path(b);tmp=path.with_suffix('.tmp.npy');np.save(tmp,z);tmp.replace(path);self.cache.pop(int(b),None)
 def read(self,rows,mask_only=False):
  rows=np.asarray(rows,np.int64);assert (self.row_block[rows]>=0).all(),'Evaluation embeddings are not available'
  out=np.empty(len(rows),bool) if mask_only else np.empty((len(rows),2048),np.float32)
  for b in np.unique(self.row_block[rows]):
   ix=np.flatnonzero(self.row_block[rows]==b);rr=rows[ix]
   if mask_only:out[ix]=True if self.path(b).exists() else self.base_mask[rr].astype(bool)
   elif self.path(b).exists():out[ix]=self.get(b)[self.row_offset[rr]]
   else:assert self.base_mask[rr].all(),('unencoded cell requested',b);out[ix]=self.base[rr]
  return out
class View:
 def __init__(self,store,mask_only=False):self.store=store;self.mask_only=mask_only
 def __getitem__(self,rows):return self.store.read(rows,self.mask_only)
