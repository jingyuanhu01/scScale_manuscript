"""Export completed pretrained-scGPT results for the same companion layout."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.cluster import KMeans
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';SOURCE=ROOT/'jingyuan/figure3_scvi';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained');DEST=W/'plot_data';DEST.mkdir(exist_ok=True)
sys.path.insert(0,str(SOURCE/'code'))
from trajectory_compat import Slingshot
SEED=20260819;fractions=[.15,.5,.8,1.]
def save(name,t):t.to_csv(DEST/name,index=False,compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
def folder(cohort,f):return STORE/'outputs'/cohort/f'snapshot_f{round(f*100):03d}'
meta=pd.read_csv(SOURCE/'inputs/native/metadata.csv.gz');raw=[np.load(folder('native',f)/'umap.npy') for f in fractions];target=raw[-1]-raw[-1].mean(0);coordinates=[];centres=[];edges=[]
pt=pd.read_csv(ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/24_pseudotime/24_frozen_pseudotime_task_basis.csv.gz').set_index('cell_id').loc[meta.cell_id,'Activation_pseudotime'].to_numpy();pt=(pt-pt.min())/np.ptp(pt)
for j,(f,u) in enumerate(zip(fractions,raw)):
 u=u-u.mean(0);rotation,_=orthogonal_procrustes(u,target);u=u@rotation;u*=max(float(np.sum(u*target)/np.sum(u*u)),0)
 coordinates.append(meta[['cell_id','Cell_type','Time_point']].assign(information_fraction=f,umap_1=u[:,0],umap_2=u[:,1]))
 labels=KMeans(n_clusters=12,n_init=20,random_state=SEED+500+j).fit_predict(u);root=int(np.argmin([np.median(pt[labels==k]) for k in range(12)]));model=Slingshot(u,np.eye(12)[labels],start_node=root)
 tree=[(int(a),int(b)) for a,targets in model.tree.items() for b in targets];assert len(tree)==11
 for k in range(12):
  c=u[labels==k].mean(0);centres.append(dict(information_fraction=f,cluster_id=k,umap_1=c[0],umap_2=c[1],is_root=k==root))
 edges.extend(dict(information_fraction=f,source=a,target=b) for a,b in tree)
save('coordinates.csv.gz',pd.concat(coordinates));save('centres.csv',pd.DataFrame(centres));save('edges.csv',pd.DataFrame(edges))
panel=pd.read_csv(folder('network',1.)/'panel_nodes.csv');save('network_nodes.csv',panel[['gene','module','network_x','network_y']]);net=[]
for f in fractions:
 c=np.load(folder('network',f)/'panel_correlation.npy');a,b=np.triu_indices(len(c),1);keep=abs(c[a,b])>=.25
 for i,j in zip(a[keep],b[keep]):net.append(dict(information_fraction=f,source_gene=panel.iloc[i].gene,target_gene=panel.iloc[j].gene,correlation=c[i,j]))
save('network_edges.csv.gz',pd.DataFrame(net,columns=['information_fraction','source_gene','target_gene','correlation']))
save('snapshot_depths.csv',pd.read_csv(SOURCE/'manifests/snapshot_depths.csv'));save('information.csv.gz',pd.read_csv(W/'information.csv')[['task','depth_index','view_id','U','I_empirical']]);save('curves.csv',pd.read_csv(W/'curves.csv')[['task','U','I_fitted']]);save('recovery.csv',pd.read_csv(W/'recovery.csv'))
manifest={}
for p in DEST.iterdir():
 t=pd.read_csv(p);manifest[p.name]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(t),columns=list(t.columns))
assert len(manifest)==9
(W/'PLOT_DATA.json').write_text(json.dumps(manifest,indent=2)+'\n');print('EXPORTED',len(manifest),'tables',flush=True)
