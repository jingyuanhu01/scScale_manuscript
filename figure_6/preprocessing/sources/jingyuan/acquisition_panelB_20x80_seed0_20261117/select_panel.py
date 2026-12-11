from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import lil_matrix
import pyarrow.dataset as ds
H=Path(__file__).resolve().parent;B=H.parent;old=pd.read_csv(B/'acquisition_20x80_seed0_20261117/conditions.csv');pilot=old[old.pilot];pl=set(pilot.cell_name);pdg=set(pilot.drug)
M=B/'tahoe_full_panel_20drug_10line_20261026';g=pd.read_csv(M/'all_condition_counts.csv');meta=pd.read_csv(M/'drugs.csv');lookup={str(r.drug).strip().casefold():r.canonical_smiles for r in meta.itertuples()}
sys.path.insert(0,str(M/'bank/pythonlibs'))
from rdkit import Chem
valid={d for d in g.drug.dropna().unique() if isinstance(lookup.get(d.strip().casefold()),str) and Chem.MolFromSmiles(lookup[d.strip().casefold()]) is not None}
q=g[(g.plate=='plate6')&(g.n_agents==1)&g.drug.isin(valid)].copy();p=q.pivot_table(index='cell_name',columns='drug',values='n_cells',aggfunc='min').fillna(0)
C=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028');cg=pd.read_csv(C/'groups.csv');ctrl=cg[(cg.kind=='control')&(cg.plate=='plate6')];p=p.loc[p.index.intersection(ctrl.cell_name)]
lines=p.index.tolist();drugs=p.columns.tolist();nl=len(lines);nd=len(drugs);N=nl+nd
bad=np.argwhere(p.to_numpy()<750);A=lil_matrix((len(bad)+2,N));A[0,:nl]=1;A[1,nl:]=1
for k,(i,j) in enumerate(bad,2):A[k,i]=1;A[k,nl+j]=1
lo=np.r_[20,80,np.full(len(bad),-np.inf)];hi=np.r_[20,80,np.ones(len(bad))]
lb=np.zeros(N);ub=np.ones(N)
for i,l in enumerate(lines):
 if l in pl:lb[i]=1
for j,d in enumerate(drugs):
 if d in pdg:lb[nl+j]=1
nov=np.r_[[l not in set(old.cell_name) for l in lines],[d not in set(old.drug) for d in drugs]].astype(int)
rng=np.random.default_rng(20261118);cost=-nov+rng.uniform(0,1e-5,N)
r=milp(c=cost,integrality=np.ones(N),bounds=Bounds(lb,ub),constraints=LinearConstraint(A.tocsr(),lo,hi),options={'time_limit':60,'mip_rel_gap':0})
assert r.x is not None,r.message;sel=r.x>.5;ls=[l for l,x in zip(lines,sel[:nl]) if x];dd=[d for d,x in zip(drugs,sel[nl:]) if x]
assert len(ls)==20 and len(dd)==80 and set(pl)<=set(ls) and pdg<=set(dd) and (p.loc[ls,dd]>=750).all().all()
newl=sorted(set(ls)-set(old.cell_name));newd=sorted(set(dd)-set(old.drug));audit={}
encoded=np.load(C/'cache/encoded.npy',mmap_mode='r');z=np.load(C/'cache/Z.npy',mmap_mode='r');y=np.load(C/'cache/Y.npy',mmap_mode='r')
for l in newl:
 gid=int(ctrl[ctrl.cell_name==l].group_id.iloc[0]);m=ds.dataset(C/'cache/metadata.parquet').to_table(filter=ds.field('group_id')==gid).to_pandas().sort_values('within_group');rows=m.row.to_numpy();audit[l]={'group_id':gid,'cells':len(rows),'encoded':int(encoded[rows].sum()),'Z_finite':bool(np.isfinite(z[rows]).all()),'Y_finite':bool(np.isfinite(y[rows]).all())};assert len(rows)>=750
receipt={'panel':'20x80','pilot_retained':True,'minimum_QC_cells':750,'selection':'Maximize total replaced line and drug identities, fixed pilot, same plate6; seeded tiny tie-break; metadata and chemical validity only','solver_status':int(r.status),'solver_message':r.message,'objective_replaced_identities':int(nov@sel),'line_names':ls,'drug_names':dd,'new_lines':newl,'new_drugs':newd,'removed_lines':sorted(set(old.cell_name)-set(ls)),'removed_drugs':sorted(set(old.drug)-set(dd)),'controls_audit':audit}
(H/'PANEL_SELECTION.json').write_text(json.dumps(receipt,indent=2));q[q.cell_name.isin(ls)&q.drug.isin(dd)].to_csv(H/'selected_metadata.csv',index=False);print(json.dumps(receipt,indent=2))
