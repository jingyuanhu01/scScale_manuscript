from pathlib import Path
import json,hashlib
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
V=W/'inference3';p=V/'inputs.json';d=json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
src=W/'chat/data/conversations/test.jsonl';assert sha(src)==d['test']
gold={}
for r in map(json.loads,src.open()):gold.setdefault(r['cell_index'],{})[r['task']]=r['expected']
def phrase(g):return 'The annotated cell type is %s, the annotated tissue is %s, and the sample disease annotation is %s.'%tuple(g)
def get(i):
 a=gold[i];g=[a[k] for k in ['cell_type','tissue','disease']];out=[g]
 for cp,n in [(0,2220),(12,35520),(39,12800000)]:
  j=d['ids'].index(i)//128*128;pair='mistral-scgpt'
  x=json.loads((V/pair/f'cp{cp:02d}/{j:05d}.json').read_bytes())
  assert x['design']==sha(p) and x['pair']==pair and x['best']==d['pairs'][pair] and x['n_seed']==[n,0] and x['cp']==cp and x['ids']==d['ids'][j:j+128]
  s=x['pred'][x['ids'].index(i)]
  v=s.rstrip('.').removeprefix('The annotated cell type is ').removesuffix('.').replace(', the annotated tissue is ','|').replace(', and the sample disease annotation is ','|').split('|')
  if len(v)!=3 or phrase(v).rstrip('.')!=s.rstrip('.'):return
  out.append(v)
 return out
if __name__=='__main__':
 print(21430,get(21430))
 for i in d['ids'][:512]:
  a=get(i)
  if a and a[0]==a[3] and max(map(len,sum(a,[])))<=19 and a[0][0]!=a[1][0] and a[1][1]!=a[0][1] and a[2]!=a[1] and a[0]!=a[2]:print(i,a)
