from pathlib import Path
import sys,os,json,hashlib,importlib.util,fcntl,time
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,z):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(z,indent=2)+'\n');q.replace(p)
def module(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
family,mode=sys.argv[1:3];assert family in ['scgpt','scvi'];base=B/'encoders'/family;align=base/'alignment'
lock=(W/'locks'/('alignment_'+family+'.lock')).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ready=read(B/'ALIGNMENT_INPUTS_READY.json');assert ready['status']=='PASS' and ready['cohort_sha256']==sha(W/'data/cohort/COMPLETE.json')
sys.path.insert(0,str(align/'scripts'));sys.path.insert(0,str(base/'scripts'))
from common import verify_code
verify_code()
import torch
assert torch.cuda.is_available();assert torch.cuda.get_device_properties(0).total_memory>=19*1024**3;start=time.time();print('DEVICE',torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory,flush=True)
text=module('text_features',align/'scripts/text_features.py');text.text()
f=module('family_features',base/'scripts/features.py')
if mode=='smoke':
 f.verify();f.extract(0)
 t=module('head_training',align/'scripts/03_train.py');t.smoke()
 r=read(align/'outputs/head_smoke/COMPLETE.json');assert r['status']=='PASS'
 write(W/'alignment'/family/'SMOKE.json',{'status':'PASS','seconds':time.time()-start,'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'feature_seconds':read(align/'outputs/features_v1/checkpoint_00.json')['seconds'],'head_test':r,'device':torch.cuda.get_device_name(0),'cohort_sha256':ready['cohort_sha256']})
else:
 assert read(W/'alignment'/family/'SMOKE.json')['status']=='PASS'
 for i in map(int,sys.argv[3:]):
  sys.argv=['features.py','--index',str(i)];f.main()
  print('CHECKPOINT_ALIGNMENT_COMPLETE',family,i,flush=True)
