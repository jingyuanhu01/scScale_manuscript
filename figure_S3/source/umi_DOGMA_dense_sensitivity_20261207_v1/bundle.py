from pathlib import Path
import sys,subprocess,concurrent.futures
D=Path(__file__).resolve().parent
start,stop,workers=map(int,sys.argv[1:])
def work(i):
    out=D/'runs'/f'rep{i:02d}'/'COMPLETE.json'
    if out.exists():raise RuntimeError('Existing run: '+str(out))
    with (D/'logs'/f'rep{i:02d}.out').open('w') as f:
        subprocess.run([sys.executable,'-u',str(D/'run_rep.py'),str(i)],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert out.exists()
    return i
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    for f in concurrent.futures.as_completed([pool.submit(work,i) for i in range(start,stop)]):print('COMPLETED',f.result(),flush=True)
