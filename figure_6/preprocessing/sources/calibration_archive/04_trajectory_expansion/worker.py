"""04B: unchanged CPU simulation engine; isolated output per additional trajectory."""
from pathlib import Path
import os,sys,json,hashlib,shutil,traceback
import pandas as pd
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'03_execution'));import worker_cpu as w
idx=int(os.environ['SLURM_ARRAY_TASK_ID']);task=pd.read_csv(H/'tasks.csv').set_index('task_id').loc[idx];bid=task.burn_id;tid=task.trajectory_id;original=w.R;dest=original/'trajectory_expansion'/'burnins'/bid;dest.mkdir(parents=True,exist_ok=True);out=dest/'trajectories'/tid;out.mkdir(parents=True,exist_ok=True)
try:
 cp=original/'burnins'/bid/'pilot.pt';manifest=json.loads((H/'DESIGN.json').read_text());assert hashlib.sha256(cp.read_bytes()).hexdigest()==manifest['pilot_sha256'][bid]
 d=w.Data(bid);a=w.Adapter('prnet',d);pilot=w.load(cp);tmp=dest/('baseline_'+str(idx)+'.tmp');shutil.copyfile(original/'burnins'/bid/'baseline_rho.npy',tmp);os.replace(tmp,dest/'baseline_rho.npy');members=pd.read_csv(H/'trajectory_combinations.csv');members=members[members.trajectory_id.eq(tid)];assert len(members)==10
 if task.source=='replicate':w.R=original/'old_old_replicate'
 save=w.save
 def routed(p,obj):
  p=Path(p)
  if p==dest/'progress.json':p=out/'progress.json'
  save(p,obj)
 w.save=routed;w.simulate(bid,dest,d,a,tid,members,pilot)
 (out/'ERROR.json').unlink(missing_ok=True)
except Exception:
 w.save(out/'ERROR.json',dict(job=os.environ.get('SLURM_JOB_ID'),traceback=traceback.format_exc()));raise
