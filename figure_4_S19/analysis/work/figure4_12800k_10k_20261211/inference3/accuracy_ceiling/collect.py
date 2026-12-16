from pathlib import Path
from collections import Counter
import json,hashlib,concurrent.futures
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
V=W/'inference3';O=W/'accuracy_ceiling';O.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((V/'inputs.json').read_bytes());design=sha(V/'inputs.json')
test=W/'chat/data/conversations/test.jsonl';assert sha(test)==d['test']
ids=d['ids'];assert len(set(ids))==len(ids)==10000
tasks=['cell_type','tissue','disease']
labels={i:{} for i in ids}
for r in map(json.loads,test.open()):
 if r['task'] in tasks:labels[r['cell_index']][r['task']]=r['expected']
gold={i:tuple(row[t] for t in tasks) for i,row in labels.items()}
assert set(ids)==set(gold)
def get(job):
 pair,cp,n,seed=job
 root=V/pair/f'cp{cp:02d}'
 meta=json.loads((root/'complete.json').read_bytes())
 assert meta['n']==10000 and meta['design']==design
 a=Counter()
 for i in range(0,10000,d['chunk']):
  z=json.loads((root/f'{i:05d}.json').read_bytes())
  assert z['ids']==ids[i:i+d['chunk']] and len(z['ids'])==len(z['pred']) and z['design']==design and z['pair']==pair and z['cp']==cp and z['best']==d['pairs'][pair] and z['n_seed']==[n,seed]
  a.update((gold[j],s) for j,s in zip(z['ids'],z['pred']))
 assert sum(a.values())==10000
 return [pair,cp,n,seed,[[g,s,k] for (g,s),k in a.items()]]
jobs=[(p,i,n,s) for p in d['pairs'] for i,(n,s) in enumerate(d['meta'][p.rsplit('-',1)[1]])]
assert len(jobs)==630
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool,(O/'counts.tmp').open('w') as f:
 for i,row in enumerate(pool.map(get,jobs)):
  print(json.dumps(row),file=f)
  if i%20==0:print(i,row[:4],flush=True)
(O/'counts.tmp').replace(O/'counts.jsonl')
print('PASS',design)
