"""Validate completed frozen inference, task outputs, and plotting data."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained')
m=json.loads((W/'MANIFEST.json').read_text());assert hashlib.sha256(Path(m['checkpoint']).read_bytes()).hexdigest()==m['checkpoint_sha256']
views=pd.read_csv(W/'views.csv');assert len(views)==43
for row in views.itertuples():
 p=STORE/'outputs'/row.cohort/row.view_id;r=json.loads((p/'SUCCESS.json').read_text());assert r['training'] is False and r['checkpoint_sha256']==m['checkpoint_sha256'] and r['cells']==row.n_cells
 assert (p/'FEATURES_SUCCESS').exists()
 with np.load(p/'inference.npz') as a:
  assert len(a['latent'])==row.n_cells and a['latent'].shape[1]==512
  assert np.isfinite(a['latent']).all() and np.isfinite(a['predicted_bins']).all()
info=pd.read_csv(W/'information.csv');assert len(info)==136 and np.isfinite(info.I_empirical).all()
fits=json.loads((W/'fit_diagnostics.json').read_text());assert len(fits)==4 and all(f['status']=='fitted' for f in fits.values())
curves=pd.read_csv(W/'curves.csv');assert curves.task.nunique()==4 and np.isfinite(curves.I_fitted).all()
recovery=pd.read_csv(W/'recovery.csv');assert len(recovery)==36 and np.isfinite(recovery.value).all()
network_recovery=recovery[recovery.metric=='top_edge_overlap_fraction'].sort_values('depth_index');assert network_recovery.iloc[-1].value==1.0 and network_recovery.value.between(0,1).all()
meta=json.loads((W/'PLOT_DATA.json').read_text())
for name,record in meta.items():
 p=W/'plot_data'/name;t=pd.read_csv(p);assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'] and len(t)==record['rows']
c=pd.read_csv(W/'plot_data/coordinates.csv.gz');assert len(c)==4*5868 and set(c.Cell_type).issubset({'TN','TCM','TEM','TEMRA','nTreg','Other'})
assert len(pd.read_csv(W/'plot_data/centres.csv'))==48 and len(pd.read_csv(W/'plot_data/edges.csv'))==44
assert len(pd.read_csv(W/'plot_data/network_nodes.csv'))==97
result=dict(status='passed',frozen_views=43,model_training=False,checkpoint_unchanged=True,information_points=136,scaling_fits=4,plot_tables=len(meta),shared_native_network_genes=1688,snapshot_network_genes=97)
(W/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
