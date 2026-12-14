from pathlib import Path
import json, hashlib, os
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

CODE=Path(__file__).resolve().parent
P=json.loads((CODE/'protocol.json').read_text())
ROOT=Path(P['runtime'])
LAB=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write_json(path,obj):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)
def rng(*args):return np.random.default_rng(np.random.SeedSequence([P['base_seed'],*map(int,args)]))
def split_quota(groups,k,r):
 g=np.unique(groups);sizes=np.array([(groups==x).sum() for x in g]); ideal=k*sizes/sizes.sum();n=np.floor(ideal).astype(int)
 for j in np.argsort(-(ideal-n),kind='stable')[:k-n.sum()]:n[j]+=1
 return np.sort(np.concatenate([r.permutation(np.flatnonzero(groups==x))[:a] for x,a in zip(g,n)]))
def nested_order(groups,r):
 picks=[];time=[]
 for g in np.unique(groups):
  v=r.permutation(np.flatnonzero(groups==g)); picks.append(v);time.append((np.arange(len(v))+.5)/len(v))
 return np.concatenate(picks)[np.argsort(np.concatenate(time),kind='stable')]
def normalize(counts,total):
 x=counts.astype(np.float64).tocsr(copy=True)
 x=sp.diags(10000/np.maximum(total,1))@x
 x.data=np.log1p(x.data);return x.tocsr()
def thin(counts,total,frac,r):
 if frac==1:return normalize(counts,total)
 counts=counts.tocsr(); paneltotal=np.asarray(counts.sum(1)).ravel().astype(np.int64)
 outside=total.astype(np.int64)-paneltotal
 assert np.min(outside)>=0
 x=counts.copy();x.data=r.binomial(x.data.astype(np.int64),frac).astype(np.int32);x.eliminate_zeros()
 t=np.asarray(x.sum(1)).ravel()+r.binomial(outside,frac)
 return normalize(x,t),t
def noiseview(counts,total,frac,r):
 if frac==1:return normalize(counts,total),total.copy()
 return thin(counts,total,frac,r)
def pca_prefixes(x,ns,rank,chunk=8192):
 # Exact covariance PCA; cumulative centered covariance; dual eigensolver for small n.
 # X is CSR or dense, and no held-out row ever enters this function.
 p=x.shape[1];s=np.zeros(p);g=np.zeros((p,p),order='F');done=0
 for n in ns:
  assert n>rank and n<=x.shape[0] and n>done
  for start in range(done,n,chunk):
   z=x[start:min(start+chunk,n)]
   if sp.issparse(z):z=z.toarray()
   z=np.asarray(z,dtype=np.float64,order='C')
   s+=z.sum(0)
   g=dsyrk(1.,z,beta=1.,c=g,trans=1,lower=0,overwrite_c=1)
  done=n;m=s/n
  if n<p//2:
   z=x[:n];z=z.toarray() if sp.issparse(z) else np.array(z,copy=True)
   z=z.astype(float,copy=False)-m;u,v=eigh(z@z.T,subset_by_index=[n-rank,n-1],check_finite=False)
   if u[0]<=1e-10:raise ValueError('rank deficient training matrix')
   l=(z.T@v)/np.sqrt(u)
  else:
   c=(g+g.T-np.diag(g.diagonal()))-np.outer(s,s)/n
   u,l=eigh(c,subset_by_index=[p-rank,p-1],check_finite=False)
   if u[0]<=1e-10:raise ValueError('rank deficient training matrix')
  l=l[:,::-1];u=u[::-1]
  assert np.max(np.abs(l.T@l-np.eye(rank)))<1e-6
  yield n,m,l,u/(n-1)
def basis(z,rank=None):
 z=np.asarray(z,dtype=np.float64);z=z-z.mean(0)
 u,s,_=np.linalg.svd(z,full_matrices=False)
 r=z.shape[1] if rank is None else rank
 if not (s[r-1]>max(z.shape)*np.finfo(float).eps*s[0]):raise ValueError('rank deficient evaluation')
 return u[:,:r]
def score(qx,qy):
 r=np.linalg.svd(qx.T@qy,compute_uv=False);assert max(r)<1+1e-9
 return float(-.5*np.log1p(-np.minimum(r*r,1-1e-12)).sum()),r
