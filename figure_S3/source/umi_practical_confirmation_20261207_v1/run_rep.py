from engine import *
import time,pandas as pd
ci,rep=map(int,sys.argv[1:]);C,a,X=load(ci)
name=C['dataset'];r=C['rank'];ns=C['n_grid'];tot=a['total'];te=a['test']
cal=D/'calibration'/f'{name}.npz';receipt=json.loads(cal.with_suffix('.json').read_text());assert sha(cal)==receipt['npz_sha256']
ref=np.load(cal);tr=ref['pool'];weights=ref['weights']
streams=np.random.SeedSequence([P['seed'],ci,rep]).spawn(4);rr,rt,re,rs=[np.random.default_rng(x) for x in streams]
order=tr[nested_order(a['groups'][tr],rr)][:ns[-1]];assert len(order)==ns[-1] and not np.intersect1d(order,te).size and not np.intersect1d(order,ref['calibration']).size
c=X[order].tocsr();b=X[te].tocsr();del X;ot=tot[order];oe=tot[te]
out=ot.astype(np.int64)-np.asarray(c.sum(1)).ravel().astype(np.int64)
out_test=oe.astype(np.int64)-np.asarray(b.sum(1)).ravel().astype(np.int64)
assert out.min()>=0 and out_test.min()>=0
qy=basis(a['target']);rows=[];prev=1.;t0=time.monotonic()
for f in sorted(P['retentions'],reverse=True):
    if f<prev:
        c,out=thinner(c,out,f/prev,rt);b,out_test=thinner(b,out_test,f/prev,re)
    prev=f
    ztot=np.asarray(c.sum(1)).ravel()+out;wtot=np.asarray(b.sum(1)).ravel()+out_test
    for method in P['methods']:
        z=transform(method,c,ztot,ot,f,weights);w=transform(method,b,wtot,oe,f,weights)
        U0=ref[method];last=None
        for N in ns:
            L,e=pc(z,N,r,rs,last);last=L
            I,_=score(basis(np.asarray(w@L)),qy)
            if rep==0 and f==1. and N==next(k for k in ns if k>=1000):
                _,m,L2,_=next(pca_prefixes(z,[N],r));I2,_=score(basis(np.asarray(w@L2)-m@L2),qy)
                assert abs(I-I2)<1e-7,(method,I,I2)
            ov=float(np.mean(np.linalg.svd(U0.T@L,compute_uv=False)**2))
            rows.append(dict(dataset=name,method=method,rank=r,replicate=rep,retention=f,n=N,I=I,median_UMI=float(np.median(ztot[:N])),test_median_UMI=float(np.median(wtot)),loading_overlap=ov))
        del z,w
    print(name,rep,'depth',f,'elapsed',round(time.monotonic()-t0,2),flush=True)
dir=D/'runs'/name/f'rep{rep:02d}';dir.mkdir(parents=True,exist_ok=True)
file=dir/'scores.csv';tmp=file.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(file)
assert len(rows)==len(ns)*len(P['retentions'])*len(P['methods'])
write_json(dir/'COMPLETE.json',dict(dataset=name,rank=r,rep=rep,rows=len(rows),scores_sha256=sha(file),protocol_sha256=sha(D/'protocol.json'),source_sha256=sha(D/'run_rep.py'),engine_sha256=sha(D/'engine.py'),calibration_sha256=sha(cal),data_sha256=C['data']['receipt_sha256'],elapsed=time.monotonic()-t0))
