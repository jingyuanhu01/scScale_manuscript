from pathlib import Path
import json,numpy as np,pandas as pd
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;f=pd.read_csv(D.parent/'results/per_depth_fits.csv');c=json.loads((D/'TRAIN_TARGET_CALIBRATION.json').read_text())
p=c['p'];theta=np.array(c['theta']);qref=np.array(c['q_native']);U=f.median_UMI.to_numpy();Umin=U.min();Umax=U.max();x=(U-Umin)/(Umax-Umin);I=f.I_inf.to_numpy();K=f.K.to_numpy();sI=(f.I_inf_hi-f.I_inf_lo).to_numpy()/3.92;sK=(f.K_hi-f.K_lo).to_numpy()/3.92;qthreshold=np.sqrt(p/14000)*1.0001
rng=np.random.default_rng(202612084)
def pred(z,t,typ):
    qnative=np.exp(z[0])*qref
    frac=np.repeat(z[1],3) if typ=='common_affine' else z[1:]
    qlow=qthreshold+(qnative-qthreshold)*frac
    q=qlow[None,:]+t[:,None]*(qnative-qlow)[None,:]
    return -.5*np.log1p(-theta*q/(1+q)).sum(1),.5*np.sum(p*theta/(q*(1+(1-theta)*q)),axis=1),q
def fit(typ,target):
    n=1 if typ=='common_affine' else 3
    lb=np.r_[np.log(qthreshold/qref.min()*1.00001),np.full(n,.0001)]
    ub=np.r_[np.log(1e3),np.full(n,.999999)]
    def res(z):
        a,b,_=pred(z,x,typ)
        if target=='I':return (a-I)/sI
        if target=='K':return (b-K)/sK
        return np.r_[(a-I)/sI,(b-K)/sK]
    best=None
    for i in range(80):
        guess=np.r_[rng.uniform(max(lb[0],-5),1),rng.uniform(.1,.99,n)]
        r=least_squares(res,guess,bounds=(lb,ub),max_nfev=1500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        if best is None or r.cost<best.cost:best=r
    a,b,q=pred(best.x,x,typ)
    row=dict(model=typ,target=target,parameters=best.x.tolist(),q_native=q[-1].tolist(),q_min=q[0].tolist(),theta=theta.tolist(),R2_I=1-float(np.sum((a-I)**2)/np.sum((I-I.mean())**2)),R2_K=1-float(np.sum((b-K)**2)/np.sum((K-K.mean())**2)),RMSE_I=float(np.sqrt(np.mean((I-a)**2))),RMSE_K=float(np.sqrt(np.mean((K-b)**2))),max_std_I=float(np.max(abs(I-a)/sI)),max_std_K=float(np.max(abs(K-b)/sK)),cost=best.cost,I_fit=a.tolist(),K_fit=b.tolist(),U_min=float(Umin),U_max=float(Umax),active_mask=best.active_mask.tolist())
    return row
rows=[]
for typ in ['common_affine','factor_affine']:
    for target in ['K','I','joint']:
        r=fit(typ,target);rows.append(r);print(typ,target,'R2',r['R2_I'],r['R2_K'],'q_min',r['q_min'],'q_native',r['q_native'],'max std',r['max_std_I'],r['max_std_K'],flush=True)
(D/'calibrated_fits.json').write_text(json.dumps(rows,indent=2)+'\n')
