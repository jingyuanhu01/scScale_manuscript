from pathlib import Path
import json,subprocess,shlex,time
H=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/panel_g_deg_replay_20261122');R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);jobs=json.loads((H/'JOBS.json').read_text());jobs.pop('reference',None);jobs.pop('evaluate',None)
src=Path('/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/tahoe_JY3_adoption_20261102_v1/source/metrics.py');code=src.read_text().split('class Evaluator:')[0];code='\n'.join(line for line in code.splitlines() if not line.startswith('W=Path'));(H/'deg_math.py').write_text(code)
T='/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/tahoe_fixed_cell_budget_20261023/.venv/bin/python';A='/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/geneformer_shared_chat_reuse/env/bin/python'
def launch(name,script,env,cpus,mem,wall,dep=None,array=None):
 cmd=['sbatch','--parsable','--no-requeue','--partition=hsph','--constraint=sapphirerapids','--job-name=deg_'+name,'--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+wall,'--output='+str(R/'logs'/(name+'_%A_%a.log'))]
 if dep:cmd+=['--dependency=afterok:'+dep,'--kill-on-invalid-dep=yes']
 if array:cmd+=['--array='+array]
 cmd+=['--wrap','export OMP_NUM_THREADS='+str(cpus)+' MKL_NUM_THREADS='+str(cpus)+' OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled; '+shlex.join([env,'-u',str(H/script)])]
 j=subprocess.check_output(cmd,text=True).strip().split(';')[0];jobs[name]=j;(H/'JOBS.json').write_text(json.dumps(jobs,indent=2));print(name,j,flush=True);return j
(H/'EVALUATION_RESOURCE_RECEIPT.json').write_text(json.dumps(dict(time=time.time(),gpus=0,reference='8CPU64G3h',evaluation='12x16CPU24G4h; max4 concurrent; after replay and reference',queue=subprocess.check_output(['squeue','-u','jingyuanhu','-o','%.18i %.12T %.6C %R'],text=True)),indent=2))
r=launch('reference','reference.py',A,8,'64G','03:00:00')
launch('evaluate','evaluate_deg.py',T,16,'24G','04:00:00',jobs['runs']+':'+r,'0-11%4')
