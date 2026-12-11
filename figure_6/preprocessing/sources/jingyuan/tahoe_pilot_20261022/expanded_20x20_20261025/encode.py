from pathlib import Path
import numpy as np,pandas as pd,json
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
W=Path(__file__).parent;G=pd.read_csv(W/'groups.csv');rng=np.random.default_rng(20261025);(W/'normalized').mkdir(exist_ok=True)
for r in G.itertuples():
 f=W/'normalized'/f'g{r.group_id:03d}.npy'
 if f.exists():continue
 x=sparse.load_npz(W/'counts'/f'g{r.group_id:02d}.npz').toarray().astype(int);m=pd.read_parquet(W/'counts'/f'g{r.group_id:02d}_cells.parquet');rho=min(1,1000/np.median(m.full_umi));rs=np.random.default_rng(20261025+r.group_id);x=rs.binomial(x,rho);np.save(f,np.log1p(x/np.maximum(x.sum(1),1)[:,None]*10000).astype('float32'))
def load(g):return np.load(W/'normalized'/f'g{g:03d}.npy')
ctrl=G[(G.plate=='plate6')&(G.kind=='control')];lines=sorted(G.cell_name.unique());drugs=sorted(G[G.kind=='treated'].drug.unique());lc={l:i for i,l in enumerate(lines)};dc={d:i for i,d in enumerate(drugs)}
if not (W/'pca.npz').exists():
 p=PCA(n_components=50,svd_solver='randomized',random_state=20261025);p.fit(np.concatenate([load(i) for i in ctrl.group_id]));np.savez(W/'pca.npz',V=p.components_,mu=p.mean_,variance=p.explained_variance_ratio_)
p=np.load(W/'pca.npz');V=p['V'].astype(float);mu=p['mu'];cm={};cz={}
for r in G[G.kind=='control'].itertuples():
 x=load(r.group_id);cm[r.plate,r.cell_name]=x.mean(0);cz[r.plate,r.cell_name]=(x-mu)@V.T
C=np.array([cm['plate6',l] for l in lines]);cc=(C-C.mean(0))@V.T;u,s,vt=np.linalg.svd(cc,full_matrices=False);context=u[:,:5]*np.sqrt(20);X=np.array([np.r_[context[i],np.eye(20)[j]] for i in range(20) for j in range(20)])
dirs=rng.normal(size=(50,128));dirs/=np.linalg.norm(dirs,axis=0);Q=dirs@dirs.T/128;quantiles=np.linspace(0,1,257);cq={k:np.quantile(z@dirs,quantiles,axis=0).T for k,z in cz.items()}
Y=np.zeros((2,400,1977));b=np.zeros((2,400,50));const=np.zeros((2,400));sig=np.zeros((2,400,1977),bool)
for r in G[G.kind=='treated'].itertuples():
 pi=['plate6','plate14'].index(r.plate);i=lc[r.cell_name]*20+dc[r.drug];x=load(r.group_id);Y[pi,i]=x.mean(0)-cm[r.plate,r.cell_name];z=(x-mu)@V.T;diff=cq[r.plate,r.cell_name]-np.quantile(z@dirs,quantiles,axis=0).T;b[pi,i]=dirs@diff.mean(1)/128;const[pi,i]=np.mean(diff**2)
 cg=G[(G.plate==r.plate)&(G.cell_name==r.cell_name)&(G.kind=='control')].group_id.iloc[0];pv=mannwhitneyu(x,load(cg),axis=0,method='asymptotic').pvalue;ix=np.argsort(pv);q=np.empty_like(pv);q[ix]=np.minimum.accumulate((pv[ix]*1977/np.arange(1,1978))[::-1])[::-1];sig[pi,i]=q<.05
 if i%20==0:print('encoded',r.plate,i,flush=True)
np.savez_compressed(W/'targets.npz',Y=Y,Z=Y@V.T,X=X,C=C,context=context,V=V,b=b,const=const,Q=Q,sig=sig);(W/'ENCODED.json').write_text(json.dumps({'basis':'plate6 controls only','cells_per_condition':1000,'genes':1977,'context_dimensions':5,'response_dimensions':50,'directions':128,'quantiles':257}));print('encoded complete',flush=True)
