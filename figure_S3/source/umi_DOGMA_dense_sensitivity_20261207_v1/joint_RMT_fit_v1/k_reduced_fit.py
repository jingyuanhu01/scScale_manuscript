from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import least_squares
D=Path(__file__).resolve().parent;f=pd.read_csv(D.parent/'results/per_depth_fits.csv');U=f.median_UMI.to_numpy();U0=U.max();x=U/U0;xl=x.min();K=f.K.to_numpy();sd=(f.K_hi-f.K_lo).to_numpy()/3.92;p=1902
rng=np.random.default_rng(202612083)
def model(params,t,typ):
    qlo,b,k0=np.exp(params[:3])
    q=qlo+b*(t-xl)
    th=.5 if typ=='fixed_half' else float(params[3])
    return k0+p*th/(2*q*(1+(1-th)*q))
rows=[]
for typ in ['fixed_half','fit_theta']:
    best=None
    lb=np.r_[np.log([np.sqrt(p/14000)*1.0001,1e-5,1e-6]),[] if typ=='fixed_half' else [.01]]
    ub=np.r_[np.log([1e4,1e5,1e3]),[] if typ=='fixed_half' else [.99]]
    for i in range(100):
        z=np.r_[rng.uniform(0,4,3),[] if typ=='fixed_half' else [rng.uniform(.1,.95)]]
        f1=least_squares(lambda z:(model(z,x,typ)-K)/sd,z,bounds=(lb,ub),max_nfev=2000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        if best is None or f1.cost<best.cost:best=f1
    y=model(best.x,x,typ)
    row=dict(type=typ,q_low=float(np.exp(best.x[0])),slope_on_scaled_U=float(np.exp(best.x[1])),K0=float(np.exp(best.x[2])),theta=.5 if typ=='fixed_half' else float(best.x[3]),R2=1-float(((y-K)**2).sum()/((K-K.mean())**2).sum()),RMSE=float(np.sqrt(np.mean((y-K)**2))),max_std=float(np.max(abs(y-K)/sd)),cost=float(best.cost),K_fit=y.tolist(),U0=float(U0),x_min=float(xl))
    rows.append(row);print(row,flush=True)
(D/'reduced_K_fits.json').write_text(json.dumps(rows,indent=2)+'\n')
