from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.optimize import milp,Bounds,LinearConstraint
B=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_pilot_20261022');W=B/'expanded_20x20_20261025';W.mkdir(exist_ok=True)
a=pd.read_csv(B/'metadata_audit/condition_counts.csv');a['drug_clean']=a.drug.str.strip();controls=a[a.drug_clean.eq('DMSO_TF')&a.dose.eq(0)&a.unit.eq('uM')];cs=controls.groupby(['plate','cell_name']).n_cells.sum().unstack('plate');eligible=cs.index[(cs[['plate6','plate14']]>=1000).all(axis=1)]
b=a[a.cell_name.isin(eligible)&a.n_agents.eq(1)&a.dose.eq(5)&a.unit.eq('uM')];p=b.pivot_table(index='cell_name',columns=['plate','drug_clean'],values='n_cells',aggfunc='min');drugs=sorted(set(b[b.plate=='plate6'].drug_clean)&set(b[b.plate=='plate14'].drug_clean));lines=sorted(eligible);cov=np.minimum(p['plate6'].reindex(index=lines,columns=drugs).fillna(0).values,p['plate14'].reindex(index=lines,columns=drugs).fillna(0).values); n=len(lines);m=len(drugs)

meta=pd.read_csv(B/'metadata_audit/drugs.csv');meta['drug_clean']=meta.drug.str.strip();moa=meta.set_index('drug_clean')['moa-fine'].fillna('unknown').to_dict();cats=sorted(set(moa.get(d,'unknown') for d in drugs));nc=len(cats);N=n+m+nc
rows=[];lo=[];hi=[]
for sl in [slice(0,n),slice(n,n+m)]:
 row=np.zeros(N);row[sl]=1;rows.append(row);lo.append(20);hi.append(20)
for i,j in zip(*np.where(cov<1000)):
 row=np.zeros(N);row[i]=1;row[n+j]=1;rows.append(row);lo.append(-np.inf);hi.append(1)
for k,cat in enumerate(cats):
 row=np.zeros(N);row[n+m+k]=1
 for j,d in enumerate(drugs):
  if moa.get(d,'unknown')==cat:row[n+j]=-1
 rows.append(row);lo.append(-np.inf);hi.append(0)
# Lexicographic objective: mechanism categories first, then marginal coverage.
c=-np.r_[(cov>=1000).sum(1)/m,(cov>=1000).sum(0)/n,np.full(nc,100.)];c+=np.arange(N)*1e-8
r=milp(c,integrality=np.ones(N),bounds=Bounds(0,1),constraints=LinearConstraint(np.array(rows),lo,hi),options={'time_limit':180})
assert r.x is not None,r.message
ls=[lines[i] for i in range(n) if r.x[i]>.5];ds=[drugs[j] for j in range(m) if r.x[n+j]>.5];s=b[b.cell_name.isin(ls)&b.drug_clean.isin(ds)].copy();assert len(ls)==len(ds)==20 and len(s)==800 and s.n_cells.min()>=1000;assert not s.duplicated(['plate','cell_name','drug_clean']).any();s.to_csv(W/'conditions.csv',index=False);controls[controls.cell_name.isin(ls)].to_csv(W/'controls.csv',index=False)
config={'cell_lines':ls,'drugs':ds,'mechanisms':{d:moa.get(d,'unknown') for d in ds},'n_mechanisms':len(set(moa.get(d,'unknown') for d in ds)),'conditions_per_plate':400,'plates':['plate6','plate14'],'min_cells':int(s.n_cells.min()),'selection':'metadata-only complete rectangle; maximize annotated fine mechanism categories then coverage degree','cross_pilot_conditions':39,'solver_optimal':bool(r.success),'solver_gap':float(r.mip_gap)};(W/'PANEL.json').write_text(json.dumps(config,indent=2));print(json.dumps(config,indent=2))
