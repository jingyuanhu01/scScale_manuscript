from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;f=pd.read_csv(D.parent/'results/per_depth_fits.csv')
u=f.median_UMI.to_numpy();U0=u.max();x=u/U0;xl=x.min()
I=f.I_inf.to_numpy();K=f.K.to_numpy()
sI=(f.I_inf_hi-f.I_inf_lo).to_numpy()/3.92
sK=(f.K_hi-f.K_lo).to_numpy()/3.92
rng=np.random.default_rng(202612082)
def fn(z,t,typ):
    if typ=='B':
        ceiling,C,A,D=np.exp(z);return ceiling-C*np.log1p(A/(t+D))
    if typ=='B_D0':
        ceiling,C,A=np.exp(z);return ceiling-C*np.log1p(A/t)
    if typ=='C':
        k,d,e=np.exp(z);return k/((t-xl+d)*(t-xl+d+e))
    if typ=='C_offset':
        k,d,e,k0=np.exp(z);return k0+k/((t-xl+d)*(t-xl+d+e))
    raise ValueError(typ)
def opt(t,y,s,typ,nt=80):
    size={'B':4,'B_D0':3,'C':3,'C_offset':4}[typ];best=None
    low=np.full(size,-16.);high=np.full(size,16.)
    for j in range(nt):
        z=rng.uniform(-3,3,size)
        r=least_squares(lambda v:(fn(v,t,typ)-y)/s,z,bounds=(low,high),max_nfev=2500,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        if best is None or r.cost<best.cost:best=r
    pred=fn(best.x,t,typ)
    return best,pred
rows=[]
for typ,y,s in [('B_D0',I,sI),('B',I,sI),('C',K,sK),('C_offset',K,sK)]:
    best,pred=opt(x,y,s,typ)
    rec=dict(type=typ,params=best.x.tolist(),positive_parameters=np.exp(best.x).tolist(),r2=1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2),rmse=np.sqrt(np.mean((y-pred)**2)),max_std_error=np.max(np.abs(y-pred)/s),cost=best.cost,predictions=pred.tolist(),U0=U0,x_min=xl)
    rows.append(rec);print(typ,'R2',rec['r2'],'rmse',rec['rmse'],'max_std_error',rec['max_std_error'],'cost',rec['cost'],'parameters',rec['positive_parameters'],flush=True)
(D/'marginal_fit_results.json').write_text(json.dumps(rows,indent=2)+'\n')
