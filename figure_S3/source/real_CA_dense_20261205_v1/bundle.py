from common_dense import *
import concurrent.futures,subprocess,os,sys
ds=sys.argv[1];start=int(sys.argv[2]);workers=int(sys.argv[3]);threads=int(sys.argv[4])
d=(BASE if ds in ['PBMC140k','DOGMA'] else ROOT)/'data'/ds
p=json.loads((d/'COMPLETE.json').read_text())
for n,h in p['hashes'].items():assert sha(d/n)==h
env=os.environ.copy()
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]=str(threads)
def work(i):
    with (ROOT/'logs'/f'{ds}_{i:02d}.out').open('w') as log:
        subprocess.run([sys.executable,'-u',str(CODE/'run_dense.py'),ds,str(i)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    assert (ROOT/'runs'/ds/f'rep{i:02d}'/'COMPLETE.json').exists()
    print(ds,i,'COMPLETE',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
    for f in concurrent.futures.as_completed([ex.submit(work,i) for i in range(start,min(start+5,P['replicates']))]):f.result()
