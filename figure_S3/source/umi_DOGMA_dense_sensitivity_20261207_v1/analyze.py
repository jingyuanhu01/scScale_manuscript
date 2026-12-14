from shared import *
from scipy.optimize import minimize_scalar
def fit(n,y,w):
 def calc(la):
  A=np.exp(la);x=np.log1p(A/n);xc=x-w@x;yc=y-w@y
  C=max(0.,-float(w@(xc*yc)/(w@(xc*xc))))
  b=w@y+C*(w@x);err=y-b+C*x
  return float(w@(err*err)),b,C,A
 grid=np.linspace(-12,18,241);err=np.array([calc(v)[0] for v in grid]);j=int(err.argmin())
 z=minimize_scalar(lambda t:calc(t)[0],bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method='bounded')
 _,b,C,A=calc(z.x);return b,C,A,j in (0,len(grid)-1)
def bootstrap(n,Y,w,idx):
 y=Y[idx].mean(1);g=np.linspace(-12,18,601);x=np.log1p(np.exp(g[:,None])/n[None,:]);xc=x-(x@w)[:,None];v=(xc*xc)@w
 ym=y@w;yc=y-ym[:,None];cov=-(yc*w)@xc.T
 C=np.maximum(0,cov/v);err=(yc*yc)@w
 e=err[:,None]-C*C*v[None,:]
 j=e.argmin(1);i=np.arange(len(j));a=g[j].copy();okay=(j>0)&(j<len(g)-1)
 t=i[okay];k=j[okay];den=e[t,k-1]-2*e[t,k]+e[t,k+1]
 p=np.divide(.5*(e[t,k-1]-e[t,k+1]),den,out=np.zeros_like(den),where=den>1e-20)
 a[okay]+=np.clip(p,-.5,.5)*(g[1]-g[0])
 A=np.exp(a);x=np.log1p(A[:,None]/n);xm=x@w;xc=x-xm[:,None]
 C=np.maximum(0,-(yc*xc)@w/((xc*xc)@w));b=ym+C*xm
 return b,C*A,~okay
R=D/'results';ns=np.array(P['n_grid'],float);depths=P['dense_retentions'];olddepths=P['old_retentions'];m=P['method']
assert sha(S/'results/DOGMA_all_scores.csv')==P['source_raw_sha256'] and sha(S/'results/DOGMA_per_depth_fits.csv')==P['source_fits_sha256']
old=pd.read_csv(S/'results/DOGMA_all_scores.csv');old=old[(old.method==m)&(old.retention.isin(olddepths))]
origfits=pd.read_csv(S/'results/DOGMA_per_depth_fits.csv');origfits=origfits[(origfits.method==m)&(origfits.retention.isin(olddepths))]
rows=[];checks=[]
for rep in range(P['replicates']):
    x=D/'runs'/f'rep{rep:02d}';c=json.loads((x/'COMPLETE.json').read_text());f=x/'scores.csv'
    assert c['scores_sha256']==sha(f) and c['protocol_sha256']==sha(D/'protocol.json') and c['source_sha256']==sha(D/'run_rep.py')
    assert c['original_scores_sha256']==sha(S/'runs/DOGMA'/f'rep{rep:02d}'/'scores.csv')
    z=pd.read_csv(f);assert len(z)==c['rows']==len(ns)*len(P['added_retentions']) and set(z.n)==set(ns) and set(z.retention)==set(P['added_retentions']) and not z.duplicated(['n','retention']).any()
    rows.append(z);checks.extend([dict(rep=rep,**k) for k in c['endpoint_checks']])
d=pd.concat([old,*rows],ignore_index=True)
assert len(d)==len(ns)*len(depths)*P['replicates'] and not d.duplicated(['replicate','retention','n']).any()
rng=np.random.default_rng(np.random.SeedSequence([OP['seed'],0,900]));idx=rng.integers(P['replicates'],size=(4000,P['replicates']))
fits=[];curves=[];adj=[];native=[];bk={};fv={};old_errors=[]
for f in depths:
    z=d[d.retention==f];Y=z.pivot(index='replicate',columns='n',values='I').reindex(columns=ns).to_numpy()
    y=Y.mean(0);sd=Y.std(0,ddof=1);w=1/np.maximum(sd,.01)**2;w/=w.sum()
    bb,cc,A,bd=fit(ns,y,w);pred=bb-cc*np.log1p(A/ns);K=cc*A
    bis,ks,bound=bootstrap(ns,Y,w,idx);bk[f]=ks;fv[f]=K
    lo,hi=np.quantile(ks,[.025,.975]);ilo,ihi=np.quantile(bis,[.025,.975]);last=z[z.n==ns[-1]]
    ff=dict(dataset='DOGMA',method=m,rank=P['rank'],retention=f,median_UMI=last.median_UMI.mean(),I_inf=bb,I_inf_lo=ilo,I_inf_hi=ihi,C=cc,A=A,K=K,K_lo=lo,K_hi=hi,boundary=bd,bootstrap_boundary_fraction=bound.mean(),R2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),RMSE=np.sqrt(np.mean((y-pred)**2)),mean_loading_overlap=last.loading_overlap.mean(),n_repeats=len(Y),source='original' if f in olddepths else 'new')
    if f in olddepths:
        orig=origfits[origfits.retention==f].iloc[0]
        for c in ['I_inf','K','K_lo','K_hi','I_inf_lo','I_inf_hi','median_UMI']:
            assert np.isclose(ff[c],orig[c],rtol=1e-7,atol=1e-8),(f,c,ff[c],orig[c])
        # Preserve the exact stored original values, including the original displayed confidence intervals.
        old_errors.append(abs(ff['K']-orig.K));ff.update(orig.to_dict());ff['source']='original';fv[f]=float(orig.K)
    fits.append(ff)
    for j,N in enumerate(ns):curves.append(dict(dataset='DOGMA',method=m,rank=P['rank'],retention=f,n=int(N),median_UMI=ff['median_UMI'],I_obs=y[j],I_fit=pred[j],I_sd=sd[j]))
for a,b in zip(depths[:-1],depths[1:]):
    delta=bk[a]-bk[b];lo,hi=np.quantile(delta,[.025,.975]);adj.append(dict(retention_low=a,retention_high=b,delta_K=fv[a]-fv[b],delta_low=lo,delta_high=hi))
for f in depths:
    lo,hi=np.quantile(bk[f]-bk[1.],[.025,.975]);native.append(dict(retention=f,delta_K=fv[f]-fv[1.],delta_low=lo,delta_high=hi))
F=pd.DataFrame(fits);A=pd.DataFrame(adj);F.to_csv(R/'per_depth_fits.csv',index=False);pd.DataFrame(curves).to_csv(R/'learning_curves.csv',index=False);A.to_csv(R/'adjacent_K_contrasts.csv',index=False);pd.DataFrame(native).to_csv(R/'native_K_contrasts.csv',index=False);d.to_csv(R/'all_scores.csv',index=False);pd.DataFrame(checks).to_csv(R/'endpoint_replay_audit.csv',index=False)
summary=dict(status='PASS',n_replicates=P['replicates'],n_depths=len(F),n_added=len(P['added_retentions']),n_scores=len(d),max_original_score_replay_error=max(k['score_abs_error'] for k in checks),max_original_fit_K_recompute_error=max(old_errors),K_strict_monotone=bool(np.all(np.diff(F.K)<0)),I_ceiling_monotone=bool(np.all(np.diff(F.I_inf)>0)),mean_R2=float(F.R2.mean()),min_overlap=float(F.mean_loading_overlap.min()),adjacent_positive=int((A.delta_K>0).sum()),adjacent_CI_positive=int((A.delta_low>0).sum()))
write_json(R/'SUMMARY.json',summary);print(json.dumps(summary,indent=2));print(F[['retention','median_UMI','source','I_inf','K','K_lo','K_hi','R2','mean_loading_overlap']].round(4).to_string(index=False));print(A.round(4).to_string(index=False))
