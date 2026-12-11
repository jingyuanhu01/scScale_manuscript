"""04P — One frozen trajectory per CPU task, exact existing checkpoint resume.
Only execution granularity and progress-file routing differ from worker_cpu.py.
"""
import os,sys,json,time,fcntl
from pathlib import Path
import pandas as pd
import worker_cpu as w
manifest=Path(sys.argv[1]);index=int(os.environ['SLURM_ARRAY_TASK_ID']);tasks=pd.read_csv(manifest);row=tasks.iloc[index];bid=row.burn_id;tid=row.trajectory_id
out=w.R/'burnins'/bid;dest=out/'trajectories'/tid;dest.mkdir(parents=True,exist_ok=True)
if (dest/'COMPLETE.json').exists():print('ALREADY_COMPLETE',tid,flush=True);sys.exit()
assert (out/'PILOT_COMPLETE.json').exists() and (out/'pilot.pt').exists()
original_save=w.save
def routed_save(path,obj):
 path=Path(path)
 if path==out/'progress.json':path=dest/'progress.json'
 original_save(path,obj)
w.save=routed_save
w.save(dest/'OWNER.json',dict(job=os.environ.get('SLURM_ARRAY_JOB_ID'),task=index,burn_id=bid,trajectory=tid,time=time.time(),threads=w.torch.get_num_threads()))
d=w.Data(bid);a=w.Adapter('prnet',d);pilot=w.load(out/'pilot.pt');m=pd.read_csv(w.D/'trajectory_combinations.csv');m=None if row.kind=='pilot_only' else m[m.trajectory_id==tid]
w.simulate(bid,out,d,a,tid,m,pilot)
print('TRAJECTORY_COMPLETE',tid,flush=True)
