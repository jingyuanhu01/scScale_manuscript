from pathlib import Path
import numpy as np,json,csv
B=Path.cwd();J=B.parents[2]
def basis(v,idx):
 u,sel,w=np.unique(idx,return_inverse=True,return_counts=True)
 x=v[u].astype(float);x-=np.average(x,axis=0,weights=w)
 e,t=np.linalg.eigh(x.T@(x*w[:,None]))
 assert e[-12]>1e-12
 q=((x@t[:,-12:])/np.sqrt(e[-12:]))[sel.reshape(-1)]
 assert np.allclose(q.T@q,np.eye(12),atol=1e-8)
 return q
def info(q,r):
 rho=np.linalg.svd(q.T@r,compute_uv=False)
 assert rho[0]<1
 return -.5*np.log1p(-rho**2).sum()
# Analytic identity check avoids a dependency on an earlier experiment.
eye=np.eye(24,12)
assert np.isclose(info(eye,np.vstack((.6*np.eye(12),.8*np.eye(12)))), -6*np.log1p(-.6**2))
a=np.load('@ROOT@/storage/figure4_12800k_10k_20261211/panelC_text12/paired.npz')
v=a['vectors'];q=basis(v,a['ref']);idx=a['pred']
rows=json.loads(Path('index.json').read_text())['rows']
assert len(rows)==len(idx)==630
rng=np.random.default_rng(20261214)
perm=[rng.permutation(10000) for _ in range(100)]
for j,(row,i) in enumerate(zip(rows,idx)):
 r=basis(v,i);null=[info(q,r[p]) for p in perm]
 row.update(I_nats=info(q,r),null_mean=np.mean(null),null_p95=np.quantile(null,.95))
 if j%42==0:print(j,row)
with open('scores.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('DONE')
