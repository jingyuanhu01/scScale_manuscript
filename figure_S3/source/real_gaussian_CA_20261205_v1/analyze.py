from run_gaussian import *
import pandas as pd
from scipy.optimize import minimize_scalar
R=CODE/'results'
def slope(n,y):
    x=1/np.asarray(n,float);x-=x.mean()
    return -(y@x)/(x@x)
def ci(v,idx):
    b=v[idx].mean(1)
    return float(v.mean()),*map(float,np.quantile(b,[.025,.975]))
def profile_fit(n,y):
    # Exact Eq.2 descriptive projection: intercept and C solved analytically for each log A.
    def calc(a):
        A=np.exp(a);x=np.log1p(A/n);z=x-x.mean()
        C=max(0.,-float((y-y.mean())@z/(z@z)))
        b=y.mean()+C*x.mean();e=y-b+C*x
        return float(e@e),C,A,b
    grid=np.linspace(-12,18,181)
    obj=np.array([calc(a)[0] for a in grid])
    j=int(obj.argmin());l,h=grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]
    opt=minimize_scalar(lambda a:calc(a)[0],bounds=(l,h),method='bounded')
    s,C,A,b=calc(opt.x)
    return dict(K_eq2=C*A,C=C,A=A,I_inf=b,rmse=np.sqrt(s/len(n)),boundary=bool(j in (0,len(grid)-1) or C==0))
def main():
    ns=np.array(P['n']);reps=np.arange(P['replicates']);raw=[]
    d=OLD/'data/PBMC140k'
    for rep in reps:
        path=ROOT/'runs'/f'rep{rep:02d}';q=json.loads((path/'COMPLETE.json').read_text());f=path/'scores.csv'
        assert q['rep']==rep and q['scores_sha256']==sha(f) and q['protocol_sha256']==sha(CODE/'protocol.json') and q['source_sha256']==sha(CODE/'run_gaussian.py') and q['data_sha256']==sha(d/'COMPLETE.json') and q['calibration_sha256']==sha(R/'CALIBRATION.json')
        z=pd.read_csv(f);assert len(z)==len(ns)*len(P['added_variance'])*len(P['ranks'])==q['rows']
        assert not z.duplicated(['n','rank','noise_index']).any() and np.isfinite(z.select_dtypes(include='number')).all().all()
        assert set(z.rep)=={rep} and np.array_equal(np.sort(z.n.unique()),ns) and np.allclose(z.groupby('noise_index').added_variance.first(),P['added_variance'])
        raw.append(z)
    d=pd.concat(raw,ignore_index=True);d.to_csv(R/'all_scores.csv',index=False)
    rng=np.random.default_rng(20261206);idx=rng.integers(len(reps),size=(4000,len(reps)))
    rows=[];diffs=[];fits=[];over=[]
    for rank in P['ranks']:
        g=d[d['rank']==rank]
        for score in ['I_heldout','I_noise_averaged','I_clean_test']:
            for win in [4000,8000,16000]:
                n=ns[ns>=win];kk={}
                for j,v in enumerate(P['added_variance']):
                    y=g[(g.noise_index==j)&g.n.isin(n)].pivot(index='rep',columns='n',values=score).reindex(index=reps,columns=n).to_numpy()
                    kk[j]=slope(n,y)
                for j,v in enumerate(P['added_variance']):
                    k=kk[j];est,lo,hi=ci(k,idx);delta,dlo,dhi=ci(k-kk[0],idx)
                    rows.append(dict(rank=rank,score=score,n_min=win,n_max=int(n.max()),n_sizes=len(n),noise_index=j,added_variance=v,variance_multiplier=P['variance_multipliers'][j],K=est,ci_low=lo,ci_high=hi,delta_vs_native=delta,delta_ci_low=dlo,delta_ci_high=dhi,replicates=len(reps)))
                    if j>0:
                        q,qlo,qhi=ci(k-kk[j-1],idx);diffs.append(dict(rank=rank,score=score,n_min=win,noise_index=j,variance_multiplier=P['variance_multipliers'][j],delta_K=q,ci_low=qlo,ci_high=qhi))
            for j,v in enumerate(P['added_variance']):
                q=g[(g.noise_index==j)&g.n.ge(1000)].groupby('n',as_index=False)[score].mean()
                fits.append(dict(rank=rank,score=score,noise_index=j,variance_multiplier=P['variance_multipliers'][j],**profile_fit(q.n.to_numpy(),q[score].to_numpy())))
        for j,v in enumerate(P['added_variance']):
            for n in ns:
                z=g[(g.noise_index==j)&g.n.eq(n)].set_index('rep').reindex(reps)
                k,lo,hi=ci(z.loading_overlap.to_numpy(),idx);m,mlo,mhi=ci(z.min_overlap.to_numpy(),idx)
                over.append(dict(rank=rank,noise_index=j,variance_multiplier=P['variance_multipliers'][j],n=int(n),overlap=k,ci_low=lo,ci_high=hi,min_overlap=m,min_ci_low=mlo,min_ci_high=mhi))
    pd.DataFrame(rows).to_csv(R/'sensitivity_estimates.csv',index=False);pd.DataFrame(diffs).to_csv(R/'paired_adjacent_contrasts.csv',index=False)
    pd.DataFrame(fits).to_csv(R/'secondary_eq2_fits.csv',index=False);pd.DataFrame(over).to_csv(R/'loading_overlap_summary.csv',index=False)
    d.groupby(['rank','noise_index','added_variance','variance_multiplier','n'],as_index=False).agg(I_heldout=('I_heldout','mean'),I_sd=('I_heldout','std'),I_noise_averaged=('I_noise_averaged','mean'),I_clean_test=('I_clean_test','mean')).to_csv(R/'learning_curves.csv',index=False)
    write_json(R/'ANALYSIS_COMPLETE.json',dict(status='PASS',verified_replicates=len(reps),rows=len(d),primary_rank=P['primary_rank'],protocol_sha256=sha(CODE/'protocol.json')))
    print(pd.DataFrame(rows).query("rank==@P['primary_rank']") if False else 'All verified.',flush=True)
if __name__=='__main__':main()
