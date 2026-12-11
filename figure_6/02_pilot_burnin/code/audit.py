from pathlib import Path
import json,hashlib,time,shutil
import torch,numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);out={}
torch.set_num_threads(2)
def finite(x):
 if torch.is_tensor(x):assert torch.isfinite(x).all()
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,(list,tuple)):
  for v in x:finite(v)
split=json.loads((R/'INPUTS_VERIFIED.json').read_text())
for name in ['PRnet','STATE']:
 p=R/name/'pilot.pt';s=torch.load(str(p),map_location='cpu',weights_only=False);r=json.loads((R/name/'COMPLETE.json').read_text());smoke=json.loads((R/name/'CPU_SMOKE.json').read_text());finite(s['model']);finite(s['optimizer']);assert len(s['optimizer']['state'])>0
 assert s['epochs']==40 and s['training_cells']==153338 and s['split_sha256']==split['split_sha256']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['checkpoint_sha256'];assert smoke['exact_resume']
 hist=pd.read_csv(R/name/'training.csv');assert list(hist.epoch)==list(range(1,41));assert np.isfinite(hist[['loss','training_rmse']]).all().all();assert int(hist.iloc[-1].updates)==r['updates']
 dest=H/'results'/name;dest.mkdir(parents=True,exist_ok=True)
 for f in ['training.csv','CPU_SMOKE.json','BASELINE_TRAINING.json','COMPLETE.json']:shutil.copy2(R/name/f,dest/f)
 out[name]=dict(checkpoint=str(p),checkpoint_sha256=r['checkpoint_sha256'],epochs=40,updates=r['updates'],training_cells=153338,first_epoch_training_rmse=float(hist.iloc[0].training_rmse),final_training_rmse=float(hist.iloc[-1].training_rmse),final_training_loss=float(hist.iloc[-1].loss),mean_last5_training_rmse=float(hist.iloc[-5:].training_rmse.mean()),mean_prior5_training_rmse=float(hist.iloc[-10:-5].training_rmse.mean()),selected_threads=smoke['selected_threads'],training_seconds=float(hist.iloc[-1].elapsed_seconds),exact_resume=True,finite_model_optimizer=True)
f=H.parent/'virtual_cell_fresh_start_20261112/frozen_model';manifest=json.loads((f/'SHA256SUMS.json').read_text());assert all(hashlib.sha256((f/n).read_bytes()).hexdigest()==v for n,v in manifest.items())
receipt=dict(status='both_pilot_models_trained_and_verified',models=out,split=split,frozen_policy_checksums_passed=len(manifest),holdout_evaluation_performed=False,acquisition_benchmarks_launched=False,time=time.time());(H/'VERIFIED.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
