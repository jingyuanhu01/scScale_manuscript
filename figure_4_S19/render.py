from pathlib import Path
import subprocess,sys
root=Path(__file__).resolve().parent
(root/'final').mkdir(exist_ok=True)
for task in (sys.argv[1:] or ['maps','scaling','supplement','s20']):
    assert task in ('supplement','scaling','framework','examples_panel','maps','s20')
    print(task,flush=True)
    subprocess.run([sys.executable,str(root/'scripts'/(task+'.py'))],cwd=root/'final',check=True)
