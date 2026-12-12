"""Fixed configuration and access to immutable canonical Figure 3 definitions."""
from pathlib import Path
import importlib.util, sys, json, hashlib, os
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
WORK=ROOT/'jingyuan/figure3_scvi'
BASE=ROOT/'jingyuan/figure3_final_audit'
NATIVE=BASE/'01_information_scaling/results/01_native_pipeline'
GRID=BASE/'02_mi_level_task_grid'
SEED=20260819
TRAIN_SEEDS=(0,1,2)
TYPES=('TN','TCM','TEM','TEMRA','nTreg')

def original(section, filename, name):
    directory=BASE/section/'code'
    previous=sys.modules.get('pipeline_config')
    if (directory/'pipeline_config.py').exists():
        spec=importlib.util.spec_from_file_location('pipeline_config',directory/'pipeline_config.py')
        cfg=importlib.util.module_from_spec(spec);sys.modules['pipeline_config']=cfg;spec.loader.exec_module(cfg)
    sys.path.insert(0,str(directory))
    spec=importlib.util.spec_from_file_location(name,directory/filename)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    sys.path.pop(0)
    if previous is not None: sys.modules['pipeline_config']=previous
    else: sys.modules.pop('pipeline_config',None)
    return module

def collapse(x):
    return next((t for t in ('TEMRA','TEM','TCM','TN','nTreg') if str(x).startswith(t)),'Other')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=str)+'\n')

def thin(x,rate,seed):
    if np.isclose(rate,1):return x.copy()
    y=x.copy();y.data=np.random.default_rng(seed).binomial(y.data.astype('int32'),rate).astype('int32');y.eliminate_zeros();return y

def norm(x):
    totals=np.asarray(x.sum(1)).ravel();y=sparse.diags(10000/np.maximum(totals,1))@x.astype('float32');y.data=np.log1p(y.data);return y.toarray()

def basis(x,rank):
    x=np.array(x,dtype='float64',copy=True);x-=x.mean(0)
    u,s,_=np.linalg.svd(x,full_matrices=False)
    if len(s)<rank or s[rank-1]<max(x.shape)*np.finfo(float).eps*s[0]:raise ValueError('Rank deficient representation')
    return u[:,:rank]

def information(a,b,seed=SEED):
    def value(t):
        g=np.clip(np.linalg.svd(a.T@t,compute_uv=False)**2,0,1-1e-12)
        return float(-.5*np.log1p(-g).sum())
    raw=value(b);rng=np.random.default_rng(seed)
    null=np.array([value(b[rng.permutation(len(b))]) for _ in range(20)])
    return dict(I_raw=raw,I_null_mean=float(null.mean()),I_null_sd=float(null.std(ddof=1)),I_empirical=max(0,raw-null.mean()))

def view_path(row):return WORK/'inputs'/str(row['cohort'])/'views'/f"{row['view_id']}.npz"
def output_path(row):return WORK/('pilot_outputs' if os.environ.get('F3S_PILOT')=='1' else 'outputs')/str(row['cohort'])/f"{row['view_id']}_seed{int(row['training_seed'])}"
def model_path(row):return WORK/('pilot_models' if os.environ.get('F3S_PILOT')=='1' else 'models')/str(row['cohort'])/f"{row['view_id']}_seed{int(row['training_seed'])}"

def scheduler_index():
    index=int(os.environ['SLURM_ARRAY_TASK_ID'])
    order=WORK/'manifests/array_order.csv'
    return int(pd.read_csv(order).iloc[index].job_index) if order.exists() else index
