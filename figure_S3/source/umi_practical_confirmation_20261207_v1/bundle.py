from pathlib import Path
import sys,json,subprocess,concurrent.futures
D=Path(__file__).resolve().parent;P=json.loads((D/'protocol.json').read_text())
ci,start,stop,workers=map(int,sys.argv[1:]);name=P['selected'][ci]['dataset']
def work(i):
    out=D/'runs'/name/f'rep{i:02d}'/'COMPLETE.json'
    if out.exists():raise RuntimeError('Existing run: '+str(out))
    with (D/'logs'/f'{name}_{i:02d}.out').open('w') as f:
        subprocess.run([sys.executable,'-u',str(D/'run_rep.py'),str(ci),str(i)],cwd=D,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert out.exists()
    return i
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    for f in concurrent.futures.as_completed([pool.submit(work,i) for i in range(start,stop)]):
        print('COMPLETED',name,f.result(),flush=True)
