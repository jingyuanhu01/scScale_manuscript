import json,hashlib,numpy as np
from pathlib import Path
from collections import Counter
from sklearn.decomposition import PCA
from umap import UMAP
P=Path.cwd();W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
O=W/'panelB_reference';O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=read(W/'inference3/inputs.json')
ck=read(P.parents[1]/'encoders/scgpt/alignment/checkpoints.json')[39]
print(ck['model_id'])
assert ck['n_cells']==12800000 and ck['pretraining_seed']==0 and d['meta']['scgpt'][39]==[12800000,0]
f=W/'encoders/scgpt/alignment/outputs/features_v1/checkpoint_39.npz'
md=read(f.with_suffix('.json'));assert md['sha256']==sha(f) and md['checkpoint_sha256']==ck['sha256']
z=np.load(f);a=np.load(W/'panelC_text12/paired.npz')
ids=a['ids'];assert ids.tolist()==d['ids'] and len(set(ids))==10000
test=W/'chat/data/conversations/test.jsonl';assert sha(test)==d['test']
rows={i:{} for i in ids};soma=z['ids']
for l in test.open():
 r=json.loads(l);i=r['cell_index'];assert r['soma_joinid']==soma[i]
 rows[i][r['task']]=r['expected']
labels=np.array([[rows[i][k] for k in ['cell_type','tissue','disease']] for i in ids])
u,ix,inv,counts=np.unique(a['ref'],return_index=True,return_inverse=True,return_counts=True)
assert np.array_equal(labels[ix][inv],labels)
X=z['vectors'][ids];Y=a['vectors'][u]
assert X.shape==(10000,128) and Y.shape==(len(ix),384)
print(X.shape,Y.shape)
for A in [labels[:,0],labels[ix,1]]:print(Counter(A).most_common(18))
print('B cell',Counter(map(tuple,labels[labels[:,0]=='B cell'])).most_common(6))
settings=dict(random_state=20261007,n_neighbors=20,min_dist=.3,metric='cosine',n_epochs=250,n_jobs=1)
def umap(x):
 p=PCA(n_components=50,random_state=20261007,svd_solver='randomized').fit_transform(x)
 y=UMAP(**settings).fit_transform(p)
 assert np.isfinite(y).all()
 print('done',len(y));return y
np.savez(O/'maps.npz',cell=umap(X),text=umap(Y),labels=labels,ix=ix,inv=inv,counts=counts,ids=ids)
Path('methods.json').write_text(json.dumps(dict(settings=settings,pca=50,cell_model=ck['model_id'],native_sha=sha(f),reference_model=read(P.parent/'panelC_text12/index.json')['encoder'],test_sha=sha(test),cells=len(ids),unique_sentences=len(u)),indent=2))
