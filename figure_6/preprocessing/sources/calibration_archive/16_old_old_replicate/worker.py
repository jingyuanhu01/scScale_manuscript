from pathlib import Path
import os,sys,shutil
import pandas as pd
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H.parent/'03_execution'));import worker_cpu as w
idx=int(os.environ['SLURM_ARRAY_TASK_ID']);bid=f'B{idx//2+1:02d}';tid=bid+'_OO'+str(idx%2+1);original=w.R;rep=original/'old_old_replicate';assert (rep/'READY.json').exists()
d=w.Data(bid);a=w.Adapter('prnet',d);pilot=w.load(original/'burnins'/bid/'pilot.pt');out=rep/'burnins'/bid;out.mkdir(parents=True,exist_ok=True);shutil.copy2(original/'burnins'/bid/'baseline_rho.npy',out/'baseline_rho.npy');members=pd.read_csv(H/'trajectory_combinations.csv');members=members[members.trajectory_id.eq(tid)];assert len(members)==10 and set(members.pair_id)<=set(d.ids)
w.R=rep
save=w.save
def routed(p,obj):
 p=Path(p)
 if p==out/'progress.json':p=out/'trajectories'/tid/'progress.json'
 save(p,obj)
w.save=routed;w.simulate(bid,out,d,a,tid,members,pilot)
