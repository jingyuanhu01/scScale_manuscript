from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;f=pd.read_csv(D.parent/'results/per_depth_fits.csv');p=1902;u=f.median_UMI.to_numpy();t=(u-u.min())/(u.max()-u.min())
Y=f.I_inf.to_numpy();K=f.K.to_numpy()
# Observed asymptotic parameters and interval-width-based weights.
sI=(f.I_inf_hi-f.I_inf_lo).to_numpy()/3.92;sK=(f.K_hi-f.K_lo).to_numpy()/3.92
sI=np.maximum(sI,1e-5);sK=np.maximum(sK,1e-4)
C=json.loads((D.parent.parent/'umi_practical_confirmation_20261207_v1/calibration/DOGMA.json').read_text());rat=np.array(C['methods']['sqrt_normalized']['q_native']);rat/=rat.min()
rng=np.random.default_rng(202612081)
loq=np.sqrt(p/14000)*1.0001
def pred(q,th):
    I=-.5*np.log1p(-th*q/(1+q)).sum(1)
    K=.5*np.sum(p*th/(q*(1+(1-th)*q)),axis=1)
    return I,K
def model(z,typ,t=t):
    if typ=='shared_equal':
        q=(np.exp(z[0])+np.exp(z[1])*t[:,None])*np.ones((1,3));th=np.repeat(z[2],3)
    elif typ=='shared_ratio':
        q=(np.exp(z[0])+np.exp(z[1])*t[:,None])*rat[None,:];th=z[2:]
    elif typ=='factor_affine':
        q=np.exp(z[:3])+t[:,None]*np.exp(z[3:6]);th=z[6:]
    else:raise ValueError(typ)
    I,K=pred(q,th);return I,K,q,th
def resid(z,typ,weight):
    a,b,_,_=model(z,typ)
    return np.r_[(a-Y)/sI,(b-K)/sK] if weight=='ci' else np.r_[(a-Y)/(Y.max()-Y.min()),(b-K)/(K.max()-K.min())]
rows=[]
for weight in ['ci','range']:
 for typ,kq,kt,nt in [('shared_equal',2,1,40),('shared_ratio',2,3,80),('factor_affine',6,3,160)]:
    lb=np.r_[np.full(kq,np.log(1e-4)),np.full(kt,1e-5)];ub=np.r_[np.full(kq,np.log(1e6)),np.full(kt,.99999)]
    if typ=='factor_affine':lb[:3]=np.log(loq)
    else:lb[0]=np.log(loq)
    best=None
    for j in range(nt):
        z=np.r_[rng.uniform(np.log(1.5),np.log(200),kq),rng.uniform(.2,.91,kt)]
        r=least_squares(resid,z,args=(typ,weight),bounds=(lb,ub),max_nfev=1800,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        if best is None or r.cost<best.cost:best=r
    a,b,q,th=model(best.x,typ)
    rr=dict(type=typ,weight=weight,cost=best.cost,R2_I=1-np.sum((Y-a)**2)/np.sum((Y-Y.mean())**2),R2_K=1-np.sum((K-b)**2)/np.sum((K-K.mean())**2),RMSE_I=np.sqrt(np.mean((Y-a)**2)),RMSE_K=np.sqrt(np.mean((K-b)**2)),max_I_std=np.max(np.abs(a-Y)/sI),max_K_std=np.max(np.abs(b-K)/sK),params=best.x.tolist(),q_low=q[0].tolist(),q_native=q[-1].tolist(),theta=th.tolist(),bounds_active=best.active_mask.tolist(),I_fit=a.tolist(),K_fit=b.tolist())
    rows.append(rr);print(typ,weight,rr['R2_I'],rr['R2_K'],rr['RMSE_I'],rr['RMSE_K'],'q',q[0],q[-1],'th',th,flush=True)
    (D/'explore_fit_results.json').write_text(json.dumps(rows,indent=2)+'\n')
