from pathlib import Path
import subprocess,json
W=Path(__file__).parent;py='/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/geneformer_shared_chat_reuse/env/bin/python'
def submit(name,dep,script,array=None):
 cmd=['sbatch','--parsable','--dependency=afterok:'+dep,'--account=rongma_lab','--partition=shared,serial_requeue','--mem=6G','--time=02:00:00','--job-name='+name,'--output='+str(W/(name+'_%A_%a.log'))]
 if array:cmd+=['--array='+array]
 cmd+=['--wrap=export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; '+py+' -u '+str(W/script)+(' $SLURM_ARRAY_TASK_ID' if array else '')];return subprocess.check_output(cmd,text=True).strip()
a=submit('merge20','55161891','merge.py');b=submit('evaluate20',a,'evaluate.py','0-4%5');c=submit('final20',b,'finalize.py');(W/'jobs.json').write_text(json.dumps({'encode':'55161891','merge':a,'evaluate':b,'finalize':c},indent=2));print(a,b,c)
