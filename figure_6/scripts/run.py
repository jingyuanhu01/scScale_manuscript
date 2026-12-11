"""Explicit CPU stage entry points. No scheduler calls or automatic reruns."""
from pathlib import Path
import argparse,json,os,subprocess,sys,shutil
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['fit','burnin','online','figures']);p.add_argument('--work',type=Path,required=True);p.add_argument('--model',choices=['PRnet','STATE'],default='PRnet');p.add_argument('--method',choices=['random','iterative','badge','iterpert_fixed'],default='iterative');p.add_argument('--seed',type=int,choices=[0,1,2],default=0);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 cfg=json.loads((a.work/'WORKSPACE.json').read_text());lab=Path(cfg['lab_root']);fit=lab/'virtual_cell_fresh_start_20261112';pilot=lab/'pilot_half_prnet_state_20261117';online=lab/'identity_holdout_restart_20261122';env=dict(os.environ,OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',OPENBLAS_NUM_THREADS='1',RESTART_SEED=str(a.seed),RESTART_DEVICE='cpu',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 if a.stage in ['burnin','online'] and cfg['mode']!='fresh':p.error('Training requires prepare_workspace.py --mode fresh in a NEW work directory')
 if a.stage=='fit':commands=[[fit/'12_first10_fit_20261115/analyze.py'],[ROOT/'01_model_fitting/code/select_frozen_s.py','--fit-root',fit],[fit/'comparison_coverage8000_20261117/fit.py'],[fit/'comparison_beta8000_20261117/fit.py']]
 elif a.stage=='burnin':commands=[[pilot/'replay_burnin.py',a.model]]
 elif a.stage=='online':commands=[[online/'run_restart.py',a.model,a.method]]
 else:commands=[[online/name] for name in ['make_panel_b.py','make_panel_c.py','make_panels_de.py','make_panels_fg.py','make_panel_h.py','render_panel_g.py']]
 for cmd in commands:
  argv=[sys.executable,*map(str,cmd)];print(json.dumps({'argv':argv,'seed':a.seed,'device':'cpu'}),flush=True)
  if not a.dry_run:subprocess.run(argv,env=env,check=True)
if __name__=='__main__':main()
