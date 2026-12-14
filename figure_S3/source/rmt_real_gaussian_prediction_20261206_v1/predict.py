from pathlib import Path
import json
import numpy as np,pandas as pd
CODE=Path(__file__).resolve().parent;R=CODE/'results';source=CODE.parent/'real_gaussian_CA_20261205_v1'
P=json.loads((source/'protocol.json').read_text());n=np.array(P['n']);scale=1/np.log(2)
def slope(n,y):
    x=1/n.astype(float);x-=x.mean();return -float(y@x/(x@x))
def model(n,qA,qB,theta,p):
    c=p/n[:,None];a=qA[None,:];b=qB[None,:]
    eta=np.maximum(a*a-c,0)/(a*(a+c))
    psi=b*eta/(1+b*eta)
    I=-.5*np.log1p(-psi*theta[None,:]).sum(1)
    return I,eta
def main():
    c=json.loads((R/'TRAIN_CALIBRATION.json').read_text());p=c['p'];tau=c['tau'];s=np.array(c['signal_variances']);theta=np.array(c['theta_Y']);q0=s/tau
    g=pd.read_csv(source/'results/learning_curves.csv');e=pd.read_csv(source/'results/sensitivity_estimates.csv')
    e=e[(e['rank']==3)&(e.score=='I_heldout')&(e.n_min==8000)].sort_values('noise_index');g=g[g['rank']==3]
    raw=pd.read_csv(source/'results/all_scores.csv');raw=raw[raw['rank']==3]
    rows=[];kr=[];ceils=[];summ=[]
    for j,v in enumerate(P['added_variance']):
        q=s/(tau+v);A=theta*p/(q*(1+(1-theta)*q));m=P['variance_multipliers'][j]
        for mode,testq,score in [('matched',q,'I_heldout'),('train_only',q0,'I_clean_test')]:
            pred,eta=model(n,q,testq,theta,p)
            # Check Eq. (21) identity above all thresholds for matched train/test.
            ceiling=-.5*np.log1p(-theta*testq/(1+testq)).sum()
            if mode=='matched':
                above=n*q.min()**2>p;check=ceiling-.5*np.log1p(A[:,None]/n[None,:]).sum(0)
                assert np.max(abs(pred[above]-check[above]))<1e-12
            sub=g[g.noise_index==j].sort_values('n');assert np.array_equal(n,sub.n)
            y=sub[score].to_numpy()
            pp=raw[raw.noise_index==j].pivot(index='rep',columns='n',values=score).reindex(columns=n)
            sd=pp.std(axis=0,ddof=1).to_numpy()
            for i,N in enumerate(n):
                rows.append(dict(noise_index=j,m=m,v=v,n=int(N),mode=mode,I_RMT=pred[i]*scale,I_obs=y[i]*scale,SD=sd[i]*scale,all_above_threshold=bool(N*q.min()**2>p)))
            obs=pp[n[-1]].to_numpy()*scale;rng=np.random.default_rng(20261206);idx=rng.integers(len(obs),size=(4000,len(obs)));lo,hi=np.quantile(obs[idx].mean(1),[.025,.975])
            ceils.append(dict(noise_index=j,m=m,v=v,mode=mode,I_infty_RMT=ceiling*scale,I_RMT_max_n=pred[-1]*scale,I_obs_max_n=y[-1]*scale,ci_low=lo,ci_high=hi))
            if mode=='matched':
                mask=n>=8000;k=slope(n[mask],pred[mask])*scale;w=e[e.noise_index==j].iloc[0]
                kr.append(dict(noise_index=j,m=m,v=v,K_RMT_window=k,K_RMT_asymptotic=.5*A.sum()*scale,K_obs=w.K*scale,ci_low=w.ci_low*scale,ci_high=w.ci_high*scale))
    d=pd.DataFrame(rows);k=pd.DataFrame(kr);z=pd.DataFrame(ceils)
    d.to_csv(R/'predicted_curves.csv',index=False);k.to_csv(R/'predicted_sensitivity.csv',index=False);z.to_csv(R/'predicted_ceiling.csv',index=False)
    for mode in ['matched','train_only']:
        for win in [25,1000,8000]:
            w=d[(d['mode']==mode)&(d.n>=win)];err=w.I_RMT-w.I_obs
            summ.append(dict(mode=mode,n_min=win,count=len(w),RMSE_bits=float(np.sqrt(np.mean(err**2))),MAE_bits=float(np.mean(np.abs(err))),bias_bits=float(err.mean())))
    err=k.K_RMT_window-k.K_obs
    summary={'score_prediction':summ,'K_RMSE':float(np.sqrt(np.mean(err**2))),'K_CI_coverage':int(((k.K_RMT_window>=k.ci_low)&(k.K_RMT_window<=k.ci_high)).sum()),'K_levels':len(k),'K_r2':float(1-np.sum(err**2)/np.sum((k.K_obs-k.K_obs.mean())**2)),'K_relative_error_highest':float(abs(err.iloc[-1])/k.K_obs.iloc[-1]),'note':'No information-score learning curves used for numerical parameter calibration; training-only reference estimates; finite-grid K comparisons.'}
    (R/'PREDICTION_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    print(k.round(3).to_string(index=False))
if __name__=='__main__':main()
