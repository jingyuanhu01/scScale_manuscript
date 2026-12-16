from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import json,csv,re,statistics as st
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
def save(p,a):
 with open(p,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
@lru_cache(None)
def norm(s):return ' '.join(re.sub(r'[^\w\s-]',' ',s.casefold()).split())
mapping={norm(r['label']):r['family'] for r in csv.DictReader(open('../panelD_accuracy/mapping.csv'))}
pattern=re.compile(r'^\s*(?:the\s+)?(?:annotated\s+)?cell type\s*(?:is\b|:)\s*(.+?)\s*[,;.\n]\s*(?:and\s+)?(?:the\s+)?(?:annotated\s+)?tissue\b',re.I)
suffix=re.compile(r'^\s*(?:of origin\s*)?(?:is\b|:)\s*(.+?)\s*[,;.\n]\s*(?:and\s+)?(?:the\s+)?(?:sample\s+|annotated\s+)?disease(?:\s+annotation)?\s*(?:is\b|:)\s*(.*)$',re.I|re.S)
@lru_cache(None)
def parse(t):
 t=t.lstrip("> ").strip();a=pattern.match(t);b=suffix.match(t[a.end():]) if a else None
 tissue=re.match(r'^\s*(?:is\b|:)\s*(.+?)[,;.]*$',t[a.end():],re.I) if a and not b else None
 return norm(a[1]) if a else '',norm(b[1]) if b else (norm(tissue[1]) if tissue else ''),norm(b[2]) if b else ''
base={(r['model'],int(r['checkpoint'])):r for r in csv.DictReader(open('../panelD_accuracy/by_seed.csv'))}
tasks=['cell','tissue','disease','family']
out=[];bad=Counter();ds=[];ref=None
for l in open(W/'accuracy_ceiling/counts.jsonl'):
 pair,cp,n,seed,data=json.loads(l);N=[Counter() for _ in tasks];H=[Counter() for _ in tasks];fail=0
 for g,t,k in data:
  p=parse(t)
  if not all(p):fail+=k;bad[t]+=k
  for i,v in enumerate(g):
   N[i][v]+=k
   if norm(v)==p[i]:H[i][v]+=k
  fam=mapping[norm(g[0])]
  if fam!='Other specified':
   N[3][fam]+=k
   if fam==mapping.get(p[0]):H[3][fam]+=k
 if ref is None:ref=N
 assert ref==N and [len(x) for x in N]==[160,137,43,8] and [sum(x.values()) for x in N]==[10000]*3+[9868]
 r=dict(pair=pair,cp=cp,n=n,seed=seed,unparsed=fail)
 for i,task in enumerate(tasks):
  r[task]=100*sum(H[i].values())/sum(N[i].values())
  r[task+'_balanced']=100*st.mean(H[i][v]/k for v,k in N[i].items())
 r['non_normal']=100*(sum(H[2].values())-H[2]['normal'])/4032
 if pair.endswith('-scgpt'):
  b=base[pair[:-6],cp]
  assert abs(r['cell']-float(b['exact_pct']))<1e-8 and abs(r['family_balanced']-float(b['balanced_pct']))<1e-8
 out.append(r)
 for v,k in sorted(N[2].items()):ds.append(dict(pair=pair,n=n,seed=seed,label=v,support=k,correct=H[2][v],recall=100*H[2][v]/k))
assert len(out)==630
save('accuracy.csv',out);save('disease_recall.csv',ds)
print('unparsed',sum(bad.values()),bad.most_common(8))
