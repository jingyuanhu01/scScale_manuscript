from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
CODE=Path(__file__).resolve().parent;sys.path.insert(0,str(CODE.parent))
from common import ROOT as OLD,sp,normalize,sha,write_json
d=OLD/'data/PBMC140k';proof=json.loads((d/'COMPLETE.json').read_text())
for k,h in proof['hashes'].items():assert sha(d/k)==h
a=np.load(d/'fixed.npz',allow_pickle=False);tr=a['train'];x=sp.load_npz(d/'panel_counts.npz');x=normalize(x[tr],a['total'][tr]);n,p=x.shape
G=np.zeros((p,p),order='F');s=np.zeros(p)
for start in range(0,n,8192):
 z=np.asarray(x[start:start+8192].toarray(),dtype=np.float64,order='C');G=dsyrk(1.,z,beta=1.,c=G,trans=1,lower=0,overwrite_c=1);s+=z.sum(0)
C=(G+G.T-np.diag(G.diagonal())-np.outer(s,s)/n)/(n-1)
eig,U=eigh(C,subset_by_index=[p-20,p-1],check_finite=False);eig=eig[::-1];U=U[:,::-1]
gaps={str(r):float((eig[r-1]-eig[r])/eig[r-1]) for r in [3,10]}
r=max([3,10],key=lambda k:gaps[str(k)])
tau=float((np.trace(C)-eig[:r].sum())/(p-r));s=float(eig[r-1]-tau)
ms=np.array([0,.5,1,2,4,6,8.]);cap=max(0,s/.8-tau);scale=min(1,cap/(8*tau));var=ms*tau*scale
assert tau>0 and s>0 and scale>0
np.savez(CODE/'results/reference_spectrum.npz',eigenvalues=eig,loadings=U,trace=np.trace(C),n=n,p=p)
write_json(CODE/'results/CALIBRATION.json',{'status':'PASS','source_receipt_sha256':sha(d/'COMPLETE.json'),'design_sha256':sha(CODE/'design_calibration.json'),'p':p,'reference_train_cells':len(tr),'eigenvalues_top20':eig.tolist(),'relative_boundary_gaps':gaps,'primary_rank':r,'secondary_rank':10 if r==3 else 3,'residual_variance_tau':tau,'weak_spike_proxy':s,'multiplier_cap_scale':scale,'added_variance':var.tolist(),'variance_in_tau_units':(var/tau).tolist(),'q_weak_proxy':(s/(tau+var)).tolist(),'reference_sha256':sha(CODE/'results/reference_spectrum.npz')})
print('CALIBRATION',json.dumps({'rank':r,'gaps':gaps,'tau':tau,'spike':s,'variance':var.tolist(),'q':(s/(tau+var)).tolist()}),flush=True)
