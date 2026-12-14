from common_dense import *
import pandas as pd
R=CODE/'results';COMMON=[1000,1250,1600,2000,3000,4000,6000]
def slope(n,y):
    x=1/np.asarray(n,float);x=x-x.mean()
    return -(y@x)/(x@x)
def intervals(v,idx):
    b=v[idx].mean(axis=1)
    return float(v.mean()),*map(float,np.quantile(b,[.025,.975]))
def cv_score(g,reps):
    # Pooled cross-validated predictive R2 on mean learning curves, common grid and all retention levels.
    a=g[g.replicate.isin(reps)&g.n.isin(COMMON)].groupby(['retention','n']).I.mean().unstack('n').reindex(index=P['retention'],columns=COMMON)
    y=a.to_numpy();assert np.isfinite(y).all()
    x=1/np.array(COMMON,dtype=float);pred=np.zeros_like(y)
    for j in range(len(x)):
        mask=np.arange(len(x))!=j;k=slope(np.array(COMMON)[mask],y[:,mask]);intercept=y[:,mask].mean(1)+k*x[mask].mean()
        pred[:,j]=intercept-k*x[j]
    sse=((y-pred)**2).sum();sst=((y-y.mean(1,keepdims=True))**2).sum()
    return float(1-sse/sst),float(np.sqrt(sse/y.size)),float(np.sqrt(sst/y.size))
def main():
    allrows=[];over=[];receipts={}
    for ds in P['datasets']:
        data=(BASE if ds in ['PBMC140k','DOGMA'] else ROOT)/'data'/ds
        fp=data/'COMPLETE.json';d=json.loads(fp.read_text())
        for n,h in d['hashes'].items():assert sha(data/n)==h
        receipts[ds]=d
        n=ngrid(min(d['train'],P['max_training']))
        for rep in range(P['replicates']):
            f=ROOT/'runs'/ds/f'rep{rep:02d}';q=json.loads((f/'COMPLETE.json').read_text())
            assert q['protocol_sha256']==sha(CODE/'protocol.json') and q['source_sha256']==sha(CODE/'run_dense.py') and q['data_sha256']==sha(fp)
            assert q['scores_sha256']==sha(f/'scores.csv') and q['overlap_sha256']==sha(f/'overlap.csv')
            s=pd.read_csv(f/'scores.csv');o=pd.read_csv(f/'overlap.csv')
            assert len(s)==len(n)*len(P['retention'])*4==q['rows'] and not s.duplicated(['n','retention','mode','rank']).any()
            assert set(s.dataset)==set(o.dataset)=={ds} and set(s.replicate)==set(o.replicate)=={rep}
            assert sorted(s.n.unique())==n and sorted(s.retention.unique())==P['retention']
            assert len(o)==len(P['retention'])*2 and np.isfinite(s.I).all() and np.isfinite(o.overlap).all()
            allrows.append(s);over.append(o)
    d=pd.concat(allrows,ignore_index=True);o=pd.concat(over,ignore_index=True)
    d.to_csv(R/'all_scores.csv',index=False);o.to_csv(R/'overlap_raw.csv',index=False)
    CV=[];rows=[];overstats=[];adj=[]
    for ds,g in d.groupby('dataset',sort=False):
        n=np.sort(g.n.unique())
        for split,reps in [('discovery',np.arange(10)),('validation',np.arange(10,20)),('all',np.arange(20))]:
            rng=np.random.default_rng(20261205);idx=rng.integers(len(reps),size=(4000,len(reps)))
            for rank in [10,3]:
                u=o[(o.dataset==ds)&(o['rank']==rank)&o.replicate.isin(reps)]
                for f in P['retention']:
                    z=u[u.retention==f].set_index('replicate').reindex(reps).overlap.to_numpy();est,lo,hi=intervals(z,idx)
                    overstats.append(dict(dataset=ds,split=split,rank=rank,retention=f,overlap=est,ci_low=lo,ci_high=hi))
                for mode in ['matched','train_only']:
                    w=g[(g['rank']==rank)&(g['mode']==mode)]
                    cv,rmse,scale=cv_score(w,reps)
                    CV.append(dict(dataset=ds,split=split,rank=rank,mode=mode,predictive_R2=cv,LOO_RMSE=rmse,within_depth_scale=scale,n_sizes=len(COMMON)))
                    for window,ns in [('primary',n[n>=1000]),('n2000',n[n>=2000]),('n4000',n[n>=4000]),('common',np.array(COMMON))]:
                        assert len(ns)>=3
                        kk={}
                        for f in P['retention']:
                            a=w[(w.retention==f)&w.replicate.isin(reps)].pivot(index='replicate',columns='n',values='I').reindex(index=reps,columns=ns).to_numpy()
                            assert np.isfinite(a).all()
                            kk[f]=slope(ns,a)
                        for f in P['retention']:
                            est,lo,hi=intervals(kk[f],idx);delta,dlo,dhi=intervals(kk[f]-kk[1.],idx)
                            rows.append(dict(dataset=ds,split=split,rank=rank,mode=mode,window=window,retention=f,n_min=int(ns.min()),n_max=int(ns.max()),n_sizes=len(ns),K=est,ci_low=lo,ci_high=hi,delta_vs_full=delta,delta_ci_low=dlo,delta_ci_high=dhi,replicates=len(reps)))
                        for f1,f2 in zip(P['retention'][:-1],P['retention'][1:]):
                            delta,lo,hi=intervals(kk[f1]-kk[f2],idx);adj.append(dict(dataset=ds,split=split,rank=rank,mode=mode,window=window,lower_retention=f1,higher_retention=f2,delta_K=delta,ci_low=lo,ci_high=hi))
    fit=pd.DataFrame(CV)
    rank=fit[(fit.split=='discovery')&(fit['rank']==10)&(fit['mode']=='matched')].sort_values('predictive_R2',ascending=False).copy()
    rank['selection_rank']=np.arange(1,len(rank)+1);val=fit[(fit.split=='validation')&(fit['rank']==10)&(fit['mode']=='matched')][['dataset','predictive_R2','LOO_RMSE']].rename(columns={'predictive_R2':'validation_R2','LOO_RMSE':'validation_RMSE'})
    rank=rank.merge(val,on='dataset');rank.to_csv(R/'dataset_fit_ranking.csv',index=False)
    fit.to_csv(R/'fit_quality_all.csv',index=False);pd.DataFrame(rows).to_csv(R/'sensitivity_estimates.csv',index=False)
    pd.DataFrame(adj).to_csv(R/'paired_adjacent_contrasts.csv',index=False);pd.DataFrame(overstats).to_csv(R/'overlap_summary.csv',index=False)
    d.groupby(['dataset','rank','mode','retention','n'],as_index=False).agg(I_mean=('I','mean'),I_sd=('I','std'),train_UMI=('train_median_UMI','mean'),test_UMI=('test_median_UMI','mean'),replicates=('replicate','count')).to_csv(R/'learning_curves.csv',index=False)
    write_json(R/'ANALYSIS_COMPLETE.json',{'status':'PASS','datasets':P['datasets'],'receipts':receipts,'verified_replicates':P['replicates']*len(P['datasets']),'rows':len(d),'selected_dataset':rank.dataset.iloc[0],'selection_criterion':'Highest discovery pooled LOO R2 for common-grid signed 1/n law at all depths; validation held-out repeats','protocol_sha256':sha(CODE/'protocol.json')})
    print(rank[['dataset','predictive_R2','validation_R2','selection_rank']].to_string(index=False),flush=True)
if __name__=='__main__':main()
