from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator,eigsh
D=Path(__file__).resolve().parent;B=D.parent;sys.path.insert(0,str(B))
from common import sp,normalize,basis,score,nested_order,sha,write_json,pca_prefixes
P=json.loads((D/'protocol.json').read_text())
def load(ci):
    C=P['selected'][ci];source=Path(C['data']['path'])
    assert sha(source/'COMPLETE.json')==C['data']['receipt_sha256']
    a=np.load(source/'fixed.npz',allow_pickle=False); X=sp.load_npz(source/'panel_counts.npz')
    return C,a,X
def transform(method,c,observed,native,f,weights):
    if method=='log_normalized':return normalize(c,observed)
    if method=='sqrt_normalized':
        z=(sp.diags(10000/np.maximum(observed,1))@c.astype(np.float64)).tocsr()
        z.data=np.sqrt(z.data);return z
    if method=='linear_fixed_exposure':
        return (sp.diags(10000/(f*np.maximum(native,1)))@c.astype(np.float64)).tocsr()
    if method=='technical_whitened':
        return (sp.diags(1/(f*np.maximum(native,1)))@c[:,weights>0].astype(np.float64)@sp.diags(weights[weights>0])).tocsr()
    raise ValueError(method)
def pc(X,N,r,rng,last=None,extra=0):
    Z=X[:N];m=np.asarray(Z.mean(0)).ravel();p=Z.shape[1];k=r+extra
    if N<p//2:
        z=Z.toarray().astype(float);z-=m
        e,u=eigh(z@z.T,subset_by_index=[N-k,N-1],check_finite=False)
        assert e[0]>1e-9
        L=(z.T@u)/np.sqrt(e);e=e/(N-1)
    else:
        T=Z.T
        def mv(v):
            v=np.asarray(v).ravel()
            return (np.asarray(T@(Z@v)).ravel()-N*m*np.dot(m,v))/(N-1)
        op=LinearOperator((p,p),matvec=mv,rmatvec=mv,dtype=np.float64)
        e,L=eigsh(op,k=k,which='LA',tol=1e-8,ncv=max(20,4*k+4),maxiter=1600,v0=rng.standard_normal(p) if last is None else last[:,0])
        assert e.min()>1e-10
    L=L[:,::-1];e=e[::-1]
    assert np.max(np.abs(L.T@L-np.eye(k)))<1e-6
    return L,e
def thinner(z,o,f,rng):
    z=z.copy();z.data=rng.binomial(z.data.astype(np.int64),f).astype(np.int32);z.eliminate_zeros()
    return z,rng.binomial(o,f)
