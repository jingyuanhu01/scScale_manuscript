from pathlib import Path
import json,hashlib,fcntl,datetime,os
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
D=W/'chat'
OLD=Path('@ROOT@/assets/legacy')
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def event(kind,**kw):
 with (W/'submission.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);m=read(B/'MANIFEST.json');m.setdefault('chat_events',[]).append(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),kind=kind,**kw));write(B/'MANIFEST.json',m)
def link(p,src):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.symlink_to(src.resolve())
 assert p.resolve()==src.resolve()
