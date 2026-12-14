from engine import *
from scipy.optimize import linear_sum_assignment
import pandas as pd
ci=int(sys.argv[1]);C,a,X=load(ci);name=C['dataset'];r=C['rank']
ref=np.load(D/'calibration'/f'{name}.npz');tr=ref['pool'];weights=ref['weights'];c=X[tr].tocsr();tot=a['total'][tr]
outside=tot.astype(np.int64)-np.asarray(c.sum(1)).ravel().astype(np.int64)
rows=[]
for f in P['retentions']:
 for rep in range(2):
  rng=np.random.default_rng(np.random.SeedSequence([P['screen_seed'],ci,rep,int(f*100)]))
  z,o=thinner(c,outside,f,rng) if f<1 else (c,outside)
  t=np.asarray(z.sum(1)).ravel()+o
  for method in P['methods']:
   Z=transform(method,z,t,tot,f,weights);L,ev=pc(Z,len(tr),r,rng,extra=1)
   ov=ref[method].T@L[:,:r];ii,jj=linear_sum_assignment(-ov**2)
   rows.append(dict(dataset=name,method=method,retention=f,rep=rep,mean_overlap=float(np.mean(np.linalg.svd(ov,compute_uv=False)**2)),min_assigned=float(np.min(ov[ii,jj]**2)),gap=float((ev[r-1]-ev[r])/ev[r-1])))
   del Z
d=pd.DataFrame(rows);d.to_csv(D/'results'/f'{name}_RNA_screen.csv',index=False)
for m in P['methods']:
 z=d[d.method==m].groupby('retention')[['mean_overlap','min_assigned']].min().sort_index();ok=(z.mean_overlap>=.95)&(z.min_assigned>=.85);stable=1.
 for f in reversed(P['retentions']):
  if not ok.loc[f]:break
  stable=f
 print(name,m,'stable min',stable,flush=True)
