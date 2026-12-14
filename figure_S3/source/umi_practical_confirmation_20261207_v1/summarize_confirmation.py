from pathlib import Path
import json,numpy as np,pandas as pd
D=Path(__file__).resolve().parent;R=D/'results';P=json.loads((D/'protocol.json').read_text());S=json.loads((D/'STABLE_RANGES.json').read_text())
rows=[]
for v in P['selected']:
 name=v['dataset'];F=pd.read_csv(R/f'{name}_per_depth_fits.csv');T=pd.read_csv(R/f'{name}_tail_sensitivity.csv');Q=pd.read_csv(R/f'{name}_native_K_contrasts.csv');A=pd.read_csv(R/f'{name}_adjacent_K_contrasts.csv')
 for method in P['methods']:
  m=S[name][method]['min_retention'];f=F[(F.method==method)&(F.retention>=m)].sort_values('retention');q=Q[(Q.method==method)&np.isclose(Q.retention,m)].iloc[0]
  t=T[(T.method==method)&np.isclose(T.retention,m)&(T.n_min==1000)].iloc[0]
  a=A[(A.method==method)&(A.retention_low>=m)]
  row=dict(dataset=name,method=method,rank=v['rank'],replicates=P['replicates'],min_retention=m,n_depths=len(f),mean_R2=float(f.R2.mean()),mean_RMSE=float(f.RMSE.mean()),ceiling_monotone=bool(np.all(np.diff(f.I_inf)>0)),K_monotone=bool(np.all(np.diff(f.K)<0)),I_native=f.I_inf.iloc[-1],I_low=f.I_inf.iloc[0],K_native=f.K.iloc[-1],K_low=f.K.iloc[0],delta_K=q.delta_K,delta_K_lo=q.delta_low,delta_K_hi=q.delta_high,tail_delta_K=t.delta_obs,tail_delta_lo=t.delta_low,tail_delta_hi=t.delta_high,n_boundary_fits=int(f.boundary.sum()),n_adjacent_positive=int((a.delta_K>0).sum()),n_adjacent_significant_positive=int((a.delta_low>0).sum()),min_loading_overlap=float(f.mean_loading_overlap.min()))
  rows.append(row)
out=pd.DataFrame(rows);out.to_csv(R/'CONFIRMATION_STABLE_SUMMARY.csv',index=False);print(out.round(4).to_string(index=False))
