from shared import *
rep=int(sys.argv[1]);r=P['rank'];ns=P['n_grid'];C,a,X=e.load(0);te=a['test'];tr=ref['pool'];tot=a['total'];weights=ref['weights']
receipt=S/'runs/DOGMA'/f'rep{rep:02d}'/'COMPLETE.json';orig=receipt.with_name('scores.csv');proof=json.loads(receipt.read_text())
assert sha(orig)==proof['scores_sha256'] and proof['protocol_sha256']==P['source_protocol_sha256'] and proof['source_sha256']==P['source_run_sha256']
origdf=pd.read_csv(orig);origdf=origdf[origdf.method==P['method']]
streams=np.random.SeedSequence([OP['seed'],0,rep]).spawn(4)
rr,rt,re,rs=[np.random.default_rng(x) for x in streams]
streams=np.random.SeedSequence([P['bridge_seed'],rep]).spawn(3);bt,be,bs=[np.random.default_rng(x) for x in streams]
order=tr[nested_order(a['groups'][tr],rr)][:ns[-1]];assert len(order)==ns[-1] and not np.intersect1d(order,te).size
c=X[order].tocsr();b=X[te].tocsr();del X
ot=tot[order];oe=tot[te];out=ot.astype(np.int64)-np.asarray(c.sum(1)).ravel().astype(np.int64);out_test=oe.astype(np.int64)-np.asarray(b.sum(1)).ravel().astype(np.int64)
qy=basis(a['target']);prev=1.;rows=[];check=[];t0=time.monotonic()
for f in sorted(P['old_retentions'],reverse=True):
    if f<prev:
        clo,olo=e.thinner(c,out,f/prev,rt);blo,b_olo=e.thinner(b,out_test,f/prev,re)
        mids=[m for m in P['added_retentions'] if f<m<prev];assert len(mids)<=1
        if mids:
            mid=mids[0];alpha=(mid-f)/(prev-f)
            cm,om=bridge(c,clo,out,olo,alpha,bt);bm,obm=bridge(b,blo,out_test,b_olo,alpha,be)
            ztot=totals(cm,om);wtot=totals(bm,obm)
            z=e.transform(P['method'],cm,ztot,ot,mid,weights);w=e.transform(P['method'],bm,wtot,oe,mid,weights)
            last=None
            for N in ns:
                L,ev=e.pc(z,N,r,bs,last);last=L
                I,_=score(basis(np.asarray(w@L)),qy)
                ov=float(np.mean(np.linalg.svd(ref[P['method']].T@L,compute_uv=False)**2))
                rows.append(dict(dataset='DOGMA',method=P['method'],rank=r,replicate=rep,retention=mid,n=N,I=I,median_UMI=float(np.median(ztot[:N])),test_median_UMI=float(np.median(wtot)),loading_overlap=ov))
            del z,w,cm,bm
        c,out=clo,olo;b,out_test=blo,b_olo
    prev=f
    ztot=totals(c,out);wtot=totals(b,out_test)
    old=origdf[np.isclose(origdf.retention,f)].set_index('n')
    assert all(np.median(ztot[:N])==old.loc[N,'median_UMI'] for N in ns)
    assert np.median(wtot)==old.loc[ns[-1],'test_median_UMI']
    z=e.transform(P['method'],c,ztot,ot,f,weights);w=e.transform(P['method'],b,wtot,oe,f,weights)
    L,ev=e.pc(z,ns[-1],r,rs);I,_=score(basis(np.asarray(w@L)),qy)
    err=abs(I-old.loc[ns[-1],'I']);assert err<1e-7,(rep,f,err)
    check.append(dict(retention=f,score_abs_error=float(err)));del z,w
assert len(rows)==len(P['added_retentions'])*len(ns)
dest=D/'runs'/f'rep{rep:02d}';dest.mkdir(parents=True,exist_ok=True)
file=dest/'scores.csv';pd.DataFrame(rows).to_csv(file,index=False)
write_json(dest/'COMPLETE.json',dict(rep=rep,rows=len(rows),scores_sha256=sha(file),protocol_sha256=sha(D/'protocol.json'),source_sha256=sha(D/'run_rep.py'),original_scores_sha256=sha(orig),endpoint_checks=check,max_endpoint_abs_error=max(i['score_abs_error'] for i in check),elapsed=time.monotonic()-t0))
print('Done',rep,round(time.monotonic()-t0,2),flush=True)
