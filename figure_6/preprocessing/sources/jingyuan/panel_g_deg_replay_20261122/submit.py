from pathlib import Path
import subprocess,json,time,shlex
H=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/panel_g_deg_replay_20261122');R=Path(json.loads((H/'MANIFEST.json').read_text())['output'])
T='/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/tahoe_fixed_cell_budget_20261023/.venv/bin/python'
get=lambda x:subprocess.check_output(x,text=True)
assert not (H/'JOBS.json').exists()
receipt={k:get(v) for k,v in {'queue':['squeue','-u','jingyuanhu','-o','%.18i %.12T %.6C %R'],'partition':['sinfo','-p','hsph','-o','%P %a %l %D %C'],'limits':['sacctmgr','-n','show','assoc','where','user=jingyuanhu','format=Account,Partition,QOS,MaxJobs,MaxSubmit']}.items()}
receipt.update(gpus=0,cpus_per_task=16,memory='24G',max_concurrent=6,basis='Same measured CPU replay configuration as original runs',time=time.time());(H/'RESOURCE_RECEIPT.json').write_text(json.dumps(receipt,indent=2))
(H/'task.py').write_text("from pathlib import Path\nimport os,sys\nH=Path(__file__).resolve().parent\ni=int(os.environ['SLURM_ARRAY_TASK_ID']);s=i//4;m=['random','iterative','badge','iterpert_fixed'][i%4]\nos.execv(sys.executable,[sys.executable,str(H/f'seed_{s}'/'replay.py'),m]+sys.argv[1:])\n")
jobs={}
for name,args,dep,wall in [('smoke',['--smoke'],None,'00:30:00'),('runs',[], 'smoke','06:00:00')]:
 cmd=['sbatch','--parsable','--no-requeue','--partition=hsph','--constraint=sapphirerapids','--job-name=deg_'+name,'--cpus-per-task=16','--mem=24G','--time='+wall,'--array=0-11%6','--output='+str(R/'logs'/(name+'_%A_%a.log'))]
 if dep:cmd+=['--dependency=afterok:'+jobs[dep],'--kill-on-invalid-dep=yes']
 cmd+=['--wrap','export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled; '+shlex.join([T,'-u',str(H/'task.py'),*args])]
 jobs[name]=get(cmd).strip().split(';')[0];(H/'JOBS.json').write_text(json.dumps(jobs,indent=2));print(name,jobs[name],flush=True)
