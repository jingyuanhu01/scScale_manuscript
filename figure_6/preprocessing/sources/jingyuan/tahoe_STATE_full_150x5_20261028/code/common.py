import os,json,hashlib
from pathlib import Path
ROOT=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028')
ASSETS=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_protocol_v27_parallel_20261027_v1')
DATA_ROOT=ASSETS

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def seed(*parts):return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8],'little')
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)
