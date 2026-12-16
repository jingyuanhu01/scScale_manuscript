from pathlib import Path
import sys,os,json,hashlib,importlib.util,fcntl,time
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,z):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=2)+'\n');q.replace(p)
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
family,mode=sys.argv[1:3];assert family=='geneformer';align=B/'encoders/geneformer/alignment'
lock=(W/'locks/alignment_geneformer.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ready=read(B/'GENEFORMER_READY.json');assert ready['status']=='PASS' and ready['cohort_sha256']==sha(W/'data/cohort/COMPLETE.json')
sys.path.insert(0,str(align/'scripts'))
from common import verify_code,feature_path
verify_code()
import torch,numpy as np
assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory>=19*1024**3
print('DEVICE',torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory,flush=True)
f=module('geneformer_features',align/'scripts/02_features.py');t=module('head_training',align/'scripts/03_train.py')
if mode=='smoke':
 start=time.time();f.smoke();f.extract(0);t.smoke()
 r=read(align/'outputs/head_smoke/COMPLETE.json');assert r['status']=='PASS'
 write(W/'alignment/geneformer/SMOKE.json',{'status':'PASS','seconds':time.time()-start,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'feature_seconds':read(feature_path(0).with_suffix('.json'))['seconds'],'head_test':r,'device':torch.cuda.get_device_name(0),'cohort_sha256':ready['cohort_sha256']})
else:
 assert read(W/'alignment/geneformer/SMOKE.json')['status']=='PASS'
 from model import Head,project
 for i in map(int,sys.argv[3:]):
  f.extract(i);t.train(i);run=read(align/'head_runs.json')[i];head_path=align/'runs/heads_v1'/run['run_id']/'best_head.pt';z=torch.load(head_path,map_location='cpu',weights_only=False)
  head=Head().cuda();head.load_state_dict(z['model']);v=project(head,np.load(feature_path(i))['vectors']);assert v.shape==(23000,768) and np.isfinite(v).all()
  dest=W/'encoders/geneformer/outputs/aligned'/f'checkpoint_{i:02d}.npy';dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp.npy');np.save(tmp,v);tmp.replace(dest)
  write(dest.with_suffix('.json'),{'status':'PASS','sha256':sha(dest),'head_sha256':sha(head_path),'selected_step':z['step'],'cohort_sha256':sha(W/'data/cohort/cells.parquet')});del head,z,v;torch.cuda.empty_cache();print('GENEFORMER_ALIGNMENT_COMPLETE',i,flush=True)
