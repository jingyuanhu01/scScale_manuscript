from shared import *
from scipy.optimize import linear_sum_assignment
C,a,X=e.load(0);tr=ref['pool'];c=X[tr].tocsr();t=a['total'][tr];out=t.astype(np.int64)-np.asarray(c.sum(1)).ravel().astype(np.int64)
rows=[]
for f in P['added_retentions']:
    for draw in range(2):
        rng=np.random.default_rng(np.random.SeedSequence([P['screen_seed'],int(round(100*f)),draw]))
        z,o=e.thinner(c,out,f,rng);Z=e.transform(P['method'],z,totals(z,o),t,f,ref['weights'])
        L,ev=e.pc(Z,len(tr),P['rank'],rng,extra=1)
        ov=ref[P['method']].T@L[:,:P['rank']];ii,jj=linear_sum_assignment(-ov**2)
        rows.append(dict(retention=f,draw=draw,mean_overlap=float(np.mean(np.linalg.svd(ov,compute_uv=False)**2)),min_assigned=float(np.min(ov[ii,jj]**2)),median_UMI=float(np.median(totals(z,o)))))
df=pd.DataFrame(rows);df.to_csv(D/'results/RNA_only_added_depths.csv',index=False)
summary=df.groupby('retention')[['mean_overlap','min_assigned']].min()
print(summary.to_string())
print('passes all thresholds:',bool(((summary.mean_overlap>=.95)&(summary.min_assigned>=.85)).all()))
