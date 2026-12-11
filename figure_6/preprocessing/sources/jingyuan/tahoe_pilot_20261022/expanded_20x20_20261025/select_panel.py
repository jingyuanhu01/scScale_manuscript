from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import milp,Bounds,LinearConstraint
B=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_pilot_20261022');W=B/'expanded_20x20_20261025';W.mkdir(exist_ok=True)
a=pd.read_csv(B/'metadata_audit/condition_counts.csv');a['drug_clean']=a.drug.str.strip();controls=a[a.drug_clean.eq('DMSO_TF')&a.dose.eq(0)&a.unit.eq('uM')];cs=controls.groupby(['plate','cell_name']).n_cells.sum().unstack('plate');eligible=cs.index[(cs[['plate6','plate14']]>=1000).all(axis=1)]
b=a[a.cell_name.isin(eligible)&a.n_agents.eq(1)&a.dose.eq(5)&a.unit.eq('uM')];p=b.pivot_table(index='cell_name',columns=['plate','drug_clean'],values='n_cells',aggfunc='min');drugs=sorted(set(b[b.plate=='plate6'].drug_clean)&set(b[b.plate=='plate14'].drug_clean));lines=sorted(eligible);cov=np.minimum(p['plate6'].reindex(index=lines,columns=drugs).fillna(0).values,p['plate14'].reindex(index=lines,columns=drugs).fillna(0).values); n=len(lines);m=len(drugs)
rows=[];lo=[];hi=[]
for mask in [np.r_[np.ones(n),np.zeros(m)],np.r_[np.zeros(n),np.ones(m)]]:rows.append(mask);lo.append(20);hi.append(20)
for i,j in zip(*np.where(cov<1000)):
 row=np.zeros(n+m);row[i]=1;row[n+j]=1;rows.append(row);lo.append(-np.inf);hi.append(1)
# Prefer high coverage degree, with deterministic small tie breaker; no expression inspected.
c=-np.r_[(cov>=1000).sum(1)/m,(cov>=1000).sum(0)/n]-np.arange(n+m)*1e-8
r=milp(c,integrality=np.ones(n+m),bounds=Bounds(0,1),constraints=LinearConstraint(np.array(rows),lo,hi),options={'time_limit':120})
if r.x is None:
 (W/'FEASIBILITY.json').write_text(json.dumps({'feasible':False,'solver_message':r.message}));raise SystemExit(r.message)
ls=[lines[i] for i in range(n) if r.x[i]>.5];ds=[drugs[j] for j in range(m) if r.x[n+j]>.5];s=b[b.cell_name.isin(ls)&b.drug_clean.isin(ds)].copy();assert len(ls)==len(ds)==20 and len(s)==800 and s.n_cells.min()>=1000;assert not s.duplicated(['plate','cell_name','drug_clean']).any();s.to_csv(W/'conditions.csv',index=False);controls[controls.cell_name.isin(ls)].to_csv(W/'controls.csv',index=False)
config={'cell_lines':ls,'drugs':ds,'conditions_per_plate':400,'plates':['plate6','plate14'],'min_cells':int(s.n_cells.min()),'selection':'metadata-only complete rectangle, maximizing marginal coverage degree; no response values used','cross_pilot_conditions':39,'status':'coverage verified; expression extraction not yet run'};(W/'PANEL.json').write_text(json.dumps(config,indent=2));print(json.dumps(config,indent=2))
