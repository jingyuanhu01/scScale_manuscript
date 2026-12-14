from common_dense import *
import pandas as pd,time,sys,os
def run(dataset,rep):
    t0=time.monotonic();d=(BASE if dataset in ['PBMC140k','DOGMA'] else ROOT)/'data'/dataset
    proof=json.loads((d/'COMPLETE.json').read_text());a=np.load(d/'fixed.npz',allow_pickle=False);ns=ngrid(min(len(a['train']),P['max_training']))
    x=sp.load_npz(d/'panel_counts.npz');tot=a['total'];te=a['test'];tr=a['train'];groups=a['groups'];qy=basis(a['target'])
    di=P['datasets'].index(dataset);order=tr[nested_order(groups[tr],rng(50,di,rep))][:max(ns)]
    assert len(set(order))==len(order) and not np.intersect1d(order,te).size
    out=ROOT/'runs'/dataset/f'rep{rep:02d}';out.mkdir(parents=True,exist_ok=True)
    if (out/'COMPLETE.json').exists():
        q=json.loads((out/'COMPLETE.json').read_text())
        assert q['protocol_sha256']==sha(CODE/'protocol.json') and q['scores_sha256']==sha(out/'scores.csv')
        return
    rows=[];ov=[];fulltest,_=noiseview(x[te],tot[te],1.,rng(51,di,rep,0));base={}
    for f in P['retention'][::-1]:
        j=P['retention'].index(f)
        z,v=noiseview(x[order],tot[order],f,rng(52,di,rep,j))
        w,u=noiseview(x[te],tot[te],f,rng(53,di,rep,j))
        for n,m,l,e in pca_prefixes(z,ns,10):
            fproj=np.asarray(fulltest@l-m@l,dtype=float)
            mproj=fproj if f==1 else np.asarray(w@l-m@l,dtype=float)
            for rank in [10,3]:
                for mode,pr in [('matched',mproj),('train_only',fproj)]:
                    I,_=score(basis(pr[:,:rank]),qy)
                    rows.append(dict(dataset=dataset,replicate=rep,n=n,retention=f,rank=rank,mode=mode,I=I,
                        train_median_UMI=float(np.median(v[:n])),test_median_UMI=float(np.median(u)) if mode=='matched' else float(np.median(tot[te]))))
                if n==ns[-1]:
                    q=basis(fproj[:,:rank])
                    if f==1:base[rank]=q
                    cos=np.linalg.svd(base[rank].T@q,compute_uv=False)
                    ov.append(dict(dataset=dataset,replicate=rep,retention=f,rank=rank,n=n,overlap=float(np.mean(cos*cos))))
        print(dataset,rep,'retention',f,'elapsed',round(time.monotonic()-t0,1),flush=True)
    assert len(rows)==len(ns)*len(P['retention'])*4 and len(ov)==len(P['retention'])*2
    for name,vals in [('scores',rows),('overlap',ov)]:
        tmp=out/(name+'.tmp');pd.DataFrame(vals).to_csv(tmp,index=False);os.replace(tmp,out/(name+'.csv'))
    write_json(out/'COMPLETE.json',dict(dataset=dataset,replicate=rep,rows=len(rows),overlap_rows=len(ov),seconds=time.monotonic()-t0,protocol_sha256=sha(CODE/'protocol.json'),source_sha256=sha(CODE/'run_dense.py'),data_sha256=sha(d/'COMPLETE.json'),scores_sha256=sha(out/'scores.csv'),overlap_sha256=sha(out/'overlap.csv')))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
