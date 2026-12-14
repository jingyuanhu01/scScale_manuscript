import sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;B=D.parent.parent;S=B/'umi_practical_confirmation_20261207_v1'
sys.path.insert(0,str(B));sys.path.insert(0,str(S))
import engine as e
from prepare import dogma_adt
C,a,X=e.load(0)
ref=np.load(S/'calibration/DOGMA.npz');pool=ref['pool'];tr=a['train'];te=a['test'];tot=a['total']
adt=dogma_adt(a['ids'])
adt=np.log1p(adt*(10000/np.maximum(adt.sum(1),1))[:,None])
_,m,L,_=next(e.pca_prefixes(adt[tr],[len(tr)],12))
target=(adt[pool]-m)@L
Q=e.basis(target);Z=e.transform('sqrt_normalized',X[pool],tot[pool],tot[pool],1.,ref['weights'])
R=np.asarray(Z@ref['sqrt_normalized']);R-=R.mean(0);R/=np.linalg.norm(R,axis=0)
rho=(Q.T@R)**2;rho=rho.sum(0)
meta=json.loads((S/'calibration/DOGMA.json').read_text());q=np.array(meta['methods']['sqrt_normalized']['q_native']);theta=rho*(1+1/q)
assert (theta>0).all() and (theta<1).all()
out=dict(q_native=q.tolist(),rho_squared=rho.tolist(),theta=theta.tolist(),p=Z.shape[1],n_pool=len(pool),n_adt_train=len(tr),data_sha256=C['data']['receipt_sha256'],calibration_sha256=e.sha(S/'calibration/DOGMA.npz'),note='Training-only calibration of reference target recovery; no held-out scores used.')
(D/'TRAIN_TARGET_CALIBRATION.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
