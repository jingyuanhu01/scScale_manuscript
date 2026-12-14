from pathlib import Path
import sys,json
import numpy as np
import h5py
CODE=Path(__file__).resolve().parent;sys.path.insert(0,str(CODE.parent))
from common import ROOT,LAB,sp,normalize,basis,score,pca_prefixes,sha,write_json
d=ROOT/'data/PBMC140k';proof=json.loads((d/'COMPLETE.json').read_text())
for f,h in proof['hashes'].items():assert sha(d/f)==h
a=np.load(d/'fixed.npz',allow_pickle=False);tr=a['train'];te=a['test'];ids=a['ids'];groups=a['groups'];x=sp.load_npz(d/'panel_counts.npz')
source=LAB/'data/tier1_pbmc_citeseq_10x/10x_128k_flex_totalseqc_universal_v1'
paths=sorted(source.glob('*.h5'));assert len(paths)==16
adt=None;seen=np.zeros(len(ids),bool);names=None
for j,file in enumerate(paths):
    with h5py.File(file) as f:
        g=f['matrix'];ty=g['features/feature_type'][:].astype(str);ai=np.flatnonzero(ty=='Antibody Capture')
        gn=g['features/id'][:].astype(str)[ai]
        if names is None:names=gn
        else:assert np.array_equal(names,gn)
        bc=g['barcodes'][:].astype(str);loc={b:i for i,b in enumerate(bc)}
        idx=np.flatnonzero(groups==j);rawids=[s.split(':',1)[1] for s in ids[idx]];take=np.array([loc[s] for s in rawids])
        m=sp.csr_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=(len(bc),len(ty)))
        b=m[take][:,ai].toarray()
        if adt is None:adt=np.empty((len(ids),len(ai)),dtype=np.float64)
        adt[idx]=b;seen[idx]=True
    print('ADT reconstructed group',j,flush=True)
assert seen.all() and (adt.sum(1)>0).all()
adt=np.log1p(adt*(10000/np.maximum(adt.sum(1),1))[:,None])
_,m,V,_=next(pca_prefixes(adt[tr],[len(tr)],12));y_train=(adt[tr]-m)@V;y_test=(adt[te]-m)@V
rho=np.linalg.svd(basis(y_test).T@basis(a['target']),compute_uv=False)
assert rho.min()>1-1e-8, rho.min()
ref=CODE.parent/'real_gaussian_CA_20261205_v1/results'
cal=json.loads((ref/'CALIBRATION.json').read_text());z=np.load(ref/'reference_spectrum.npz')
assert sha(ref/'reference_spectrum.npz')==cal['reference_sha256']
r=cal['primary_rank'];assert r==3
U=z['loadings'][:,:r];tau=cal['residual_variance_tau'];s=z['eigenvalues'][:r]-tau
X=normalize(x[tr],a['total'][tr][np.arange(len(tr))])@U
X=X-X.mean(0);Q=basis(y_train);Xn=X/np.sqrt(np.sum(X*X,axis=0))
cov=Xn.T@Xn;assert np.max(np.abs(cov-np.eye(r)))<1e-8,cov
M=Xn.T@Q;cross=M@M.T;rho2=np.diag(cross);q0=s/tau;theta=rho2*(1+1/q0)
assert np.all((theta>0)&(theta<1)),theta
actual=score(basis(X),Q)[0];diag=-.5*np.log1p(-rho2).sum()
p=dict(status='PASS',training_cells=len(tr),test_cells=len(te),p=len(a['genes']),rank=r,tau=tau,signal_variances=s.tolist(),q_native=q0.tolist(),theta_Y=theta.tolist(),rho2=rho2.tolist(),target_cross_gram=cross.tolist(),training_reference_information_nats=float(actual),diagonal_model_information_nats=float(diag),test_target_min_canonical_overlap=float(rho.min()),source_data_sha256=sha(d/'COMPLETE.json'),source_reference_sha256=sha(ref/'reference_spectrum.npz'),source_protocol_sha256=sha(CODE/'protocol.json'))
write_json(CODE/'results/TRAIN_CALIBRATION.json',p)
print(json.dumps(p,indent=2),flush=True)
