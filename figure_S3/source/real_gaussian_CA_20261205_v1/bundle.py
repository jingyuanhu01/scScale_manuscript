from run_gaussian import *
import concurrent.futures,subprocess,os
start=int(sys.argv[1]);workers=int(sys.argv[2]);threads=int(sys.argv[3]);env=os.environ.copy()
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]=str(threads)
d=OLD/'data/PBMC140k';q=json.loads((d/'COMPLETE.json').read_text())
for k,h in q['hashes'].items():assert sha(d/k)==h
def work(i):
 out=ROOT/'runs'/f'rep{i:02d}'/'COMPLETE.json'
 if out.exists():
  p=json.loads(out.read_text());assert p['scores_sha256']==sha(out.parent/'scores.csv') and p['source_sha256']==sha(CODE/'run_gaussian.py') and p['protocol_sha256']==sha(CODE/'protocol.json');return
 with (ROOT/'logs'/f'rep{i:02d}.out').open('w') as log:subprocess.run([sys.executable,'-u',str(CODE/'run_gaussian.py'),str(i)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 assert out.exists();print('COMPLETED',i,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
 for f in concurrent.futures.as_completed([pool.submit(work,i) for i in range(start,min(start+8,P['replicates']))]):f.result()
