from pathlib import Path
import os,sys
H=Path(__file__).resolve().parent
i=int(os.environ['SLURM_ARRAY_TASK_ID']);s=i//4;m=['random','iterative','badge','iterpert_fixed'][i%4]
os.execv(sys.executable,[sys.executable,str(H/f'seed_{s}'/'replay.py'),m]+sys.argv[1:])
