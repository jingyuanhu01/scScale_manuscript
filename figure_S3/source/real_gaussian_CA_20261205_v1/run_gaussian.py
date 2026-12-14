from pathlib import Path
import sys,json,time,os
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
from common import ROOT as OLD,sp,normalize,nested_order,basis,score,sha,write_json
P=json.loads((CODE/'protocol.json').read_text());ROOT=Path(P['runtime'])
def sym(a):return a+a.T-np.diag(a.diagonal())
def combined(gxx,gww,gxw,sx,sw,n,v):
    s=sx+np.sqrt(v)*sw
    return (gxx+v*gww+np.sqrt(v)*(gxw+gxw.T)-np.outer(s,s)/n)/(n-1)
def analytic_score(clean,qy,v):
    z=clean-clean.mean(0);n,p=z.shape
    X=z.T@z/(n-1)+v*np.eye(p);cross=z.T@qy/np.sqrt(n-1);cond=X-cross@cross.T
    s1,l1=np.linalg.slogdet(X);s2,l2=np.linalg.slogdet(cond)
    assert s1==s2==1
    return float(.5*(l1-l2))
def main(rep):
    start=time.monotonic();d=OLD/'data/PBMC140k';proof=json.loads((d/'COMPLETE.json').read_text())
    a=np.load(d/'fixed.npz',allow_pickle=False);x=sp.load_npz(d/'panel_counts.npz');tr=a['train'];te=a['test'];tot=a['total'];groups=a['groups'];qy=basis(a['target'])
    streams=np.random.SeedSequence([P['seed'],rep]).spawn(3);r=[np.random.default_rng(s) for s in streams]
    order=tr[nested_order(groups[tr],r[0])][:max(P['n'])]
    assert len(set(order))==len(order) and not np.intersect1d(order,te).size
    xtr=normalize(x[order],tot[order]);xte=normalize(x[te],tot[te]);del x
    p=xtr.shape[1];wt=r[1].standard_normal((len(te),p))
    ref=np.load(CODE/'results/reference_spectrum.npz',allow_pickle=False)['loadings']
    gxx=np.zeros((p,p),order='F');gww=np.zeros((p,p),order='F');gxw=np.zeros((p,p));sx=np.zeros(p);sw=np.zeros(p)
    done=0;rows=[]
    for n in P['n']:
        for j in range(done,n,4096):
            k=min(n,j+4096);sparse=xtr[j:k];z=np.asarray(sparse.toarray(),dtype=float,order='C');w=r[2].standard_normal(z.shape)
            gxx=dsyrk(1.,z,beta=1.,c=gxx,trans=1,lower=0,overwrite_c=1)
            gww=dsyrk(1.,w,beta=1.,c=gww,trans=1,lower=0,overwrite_c=1)
            gxw+=np.asarray(sparse.T@w)
            sx+=z.sum(0);sw+=w.sum(0)
        done=n;xx=sym(gxx);ww=sym(gww)
        for j,(v,m) in enumerate(zip(P['added_variance'],P['variance_multipliers'])):
            cov=combined(xx,ww,gxw,sx,sw,n,v)
            eig,V=eigh(cov,subset_by_index=[p-10,p-1],check_finite=False);eig=eig[::-1];V=V[:,::-1]
            assert eig.min()>0 and np.max(abs(V.T@V-np.eye(10)))<1e-8
            clean=np.asarray(xte@V,dtype=float);noisy=clean+np.sqrt(v)*(wt@V)
            for rank in P['ranks']:
                qclean=basis(clean[:,:rank]);qnoisy=basis(noisy[:,:rank])
                held,_=score(qnoisy,qy);fix,_=score(qclean,qy)
                avg=analytic_score(clean[:,:rank],qy,v)
                if v==0:assert abs(avg-held)<1e-10 and abs(held-fix)<1e-10
                rho=np.linalg.svd(ref[:,:rank].T@V[:,:rank],compute_uv=False)
                rows.append(dict(rep=rep,n=n,rank=rank,noise_index=j,added_variance=v,variance_multiplier=m,
                                 I_heldout=held,I_clean_test=fix,I_noise_averaged=avg,
                                 loading_overlap=float(np.mean(rho*rho)),min_overlap=float(np.min(rho*rho)),min_eig=float(eig[rank-1])))
        print('rep',rep,'n',n,'elapsed',round(time.monotonic()-start,2),flush=True)
    out=ROOT/'runs'/f'rep{rep:02d}';out.mkdir(parents=True,exist_ok=True)
    import pandas as pd
    tmp=out/'scores.tmp';pd.DataFrame(rows).to_csv(tmp,index=False);os.replace(tmp,out/'scores.csv')
    assert len(rows)==len(P['n'])*len(P['added_variance'])*len(P['ranks'])
    write_json(out/'COMPLETE.json',dict(rep=rep,rows=len(rows),scores_sha256=sha(out/'scores.csv'),protocol_sha256=sha(CODE/'protocol.json'),source_sha256=sha(CODE/'run_gaussian.py'),data_sha256=sha(d/'COMPLETE.json'),calibration_sha256=sha(CODE/'results/CALIBRATION.json'),seconds=time.monotonic()-start))
if __name__=='__main__':main(int(sys.argv[1]))
