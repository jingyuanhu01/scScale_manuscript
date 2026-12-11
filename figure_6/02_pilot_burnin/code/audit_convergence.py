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
 p=R/name/'convergence/pilot.pt';s=torch.load(str(p),map_location='cpu',weights_only=False);r=json.loads((R/name/'convergence/COMPLETE.json').read_text());smoke=json.loads((R/name/'CPU_SMOKE.json').read_text());finite(s['model']);finite(s['optimizer']);assert len(s['optimizer']['state'])>0
 assert s['epochs']>=60 and s['training_cells']==153338 and s['split_sha256']==split['split_sha256']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==r['checkpoint_sha256'];assert smoke['exact_resume']
 hist=pd.read_csv(R/name/'convergence/training.csv');assert list(hist.epoch)==list(range(1,s['epochs']+1));assert np.isfinite(hist[['loss','training_rmse']]).all().all();assert int(hist.iloc[-1].updates)==r['updates']
 dest=H/'convergence_results'/name;dest.mkdir(parents=True,exist_ok=True)
 for f in ['training.csv','RESUME_VERIFIED.json','STOPPING_CHECKS.json','COMPLETE.json']:shutil.copy2(R/name/'convergence'/f,dest/f)
 assert r['status']=='converged_under_training_plateau_rule' and all(c['passed'] for c in r['final_checks']) and r['final_checks'][-1]['consecutive_passes']>=2
 assert hashlib.sha256((H/'STOPPING_RULE.json').read_bytes()).hexdigest()==r['rule_sha256']==s['rule_sha256']
 for c in r['final_checks']:
  ep=c['epoch'];a=hist.iloc[ep-20:ep-10];b=hist.iloc[ep-10:ep]
  for key,limit in [('loss',.005),('training_rmse',.01)]:assert abs(b[key].mean()-a[key].mean())/max(abs(a[key].mean()),1e-12)<limit
 out[name]=dict(checkpoint=str(p),checkpoint_sha256=r['checkpoint_sha256'],epochs=s['epochs'],updates=r['updates'],training_cells=153338,first_epoch_training_rmse=float(hist.iloc[0].training_rmse),final_training_rmse=float(hist.iloc[-1].training_rmse),final_training_loss=float(hist.iloc[-1].loss),mean_last5_training_rmse=float(hist.iloc[-5:].training_rmse.mean()),mean_prior5_training_rmse=float(hist.iloc[-10:-5].training_rmse.mean()),selected_threads=smoke['selected_threads'],training_seconds=float(hist.iloc[-1].elapsed_seconds),exact_resume=True,finite_model_optimizer=True)
f=H.parent/'virtual_cell_fresh_start_20261112/frozen_model';manifest=json.loads((f/'SHA256SUMS.json').read_text());assert all(hashlib.sha256((f/n).read_bytes()).hexdigest()==v for n,v in manifest.items())
receipt=dict(status='both_pilot_models_converged_under_predefined_training_rule',models=out,split=split,frozen_policy_checksums_passed=len(manifest),holdout_evaluation_performed=False,acquisition_benchmarks_launched=False,time=time.time());(H/'CONVERGENCE_VERIFIED.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
