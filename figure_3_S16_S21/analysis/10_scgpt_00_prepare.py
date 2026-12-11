from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';SOURCE=ROOT/'jingyuan/figure3_scvi';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained');MODEL=ROOT/'foundation_panelB_gpu_transfer_bundle/Application/Layer 1A/models/scgpt_human'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(2**20),b''):h.update(block)
 return h.hexdigest()
W.mkdir(exist_ok=True);STORE.mkdir(exist_ok=True)
vocab=json.loads((MODEL/'vocab.json').read_text());views=pd.read_csv(SOURCE/'manifests/views.csv');views=views[(views.cohort=='native')|((views.cohort=='network')&(views.design=='snapshot'))].copy().reset_index(drop=True);views.insert(0,'index',range(len(views)))
coverage={};audits=[]
for cohort in ['native','network']:
 genes=pd.read_csv(SOURCE/'inputs'/cohort/'genes.csv').gene.astype(str);mapped=genes.isin(vocab).to_numpy();coverage[cohort]={'total':len(genes),'mapped':int(mapped.sum()),'unmapped':genes[~mapped].tolist()}
 for row in views[views.cohort==cohort].itertuples():
  p=SOURCE/'inputs'/cohort/'views'/(row.view_id+'.npz');assert sha(p)==row.matrix_sha256
  x=sparse.load_npz(p);assert x.shape==(row.n_cells,row.n_genes)
  audits.append(dict(index=row.index,shape=x.shape,zero_mapped_cells=int((np.asarray(x[:,mapped].sum(1)).ravel()==0).sum()),sha256=row.matrix_sha256))
views.to_csv(W/'views.csv',index=False)
panel=pd.read_csv(SOURCE/'inputs/network/frozen_network_nodes.csv');coverage['fixed_network_panel']={'total':len(panel),'mapped':int(panel.gene.isin(vocab).sum()),'unmapped':panel.loc[~panel.gene.isin(vocab),'gene'].tolist()}
manifest=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),mode='frozen pretrained inference only; no training or fine-tuning',checkpoint=str(MODEL/'best_model.pt'),checkpoint_sha256=sha(MODEL/'best_model.pt'),checkpoint_config=json.loads((MODEL/'args.json').read_text()),source=str(SOURCE),storage=str(STORE),n_views=len(views),coverage=coverage,input_audit=audits,scientific_contract={'input':'same scVI matrices, cells, depth design and references','embedding':'official nonzero-gene CLS, 51 bins, max length 1200, L2 normalized','network':'pretrained MVC predicted binned expression; mapped genes only, no invented values for OOV genes','metrics':['ARI','pseudotime Spearman','top-10000 edge overlap'],'training':False,'random_seed':20260819,'batch_size':32,'inference_dtype':'autocast float16, same as official embedding path'},jobs=[],receipts=[])
(W/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Prepared',len(views),'views',coverage['fixed_network_panel'],flush=True)
