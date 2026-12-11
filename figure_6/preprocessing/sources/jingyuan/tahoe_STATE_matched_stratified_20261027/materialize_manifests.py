from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_matched_stratified_20261027');base=np.load(W/'train_rows.npy');pilot=np.load(W/'pilot.npy');m=pd.read_parquet(R/'cached_cell_uids.parquet');receipts=[]
for seed in range(2):
 order=base.copy();rng=np.random.default_rng(202610280000+seed)
 for i in range(400):order[i]=order[i,rng.permutation(750)]
 np.save(R/f'cell_order_seed{seed}.npy',order);parts=[]
 for i in np.flatnonzero(pilot):
  g=m[m.pair_id==i].set_index('group_cell_index').loc[order[i,:250]].reset_index();g['pilot_order']=np.arange(250);parts.append(g)
 f=pd.concat(parts,ignore_index=True);assert len(f)==9000 and f.cell_uid.is_unique;path=R/f'pilot_uids_seed{seed}.parquet';f.to_parquet(path,index=False);receipts.append(dict(seed=seed,cells=len(f),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
(W/'PILOT_CELL_MANIFESTS.json').write_text(json.dumps(receipts,indent=2));print('Saved exact pilot UIDs and cell orders')
