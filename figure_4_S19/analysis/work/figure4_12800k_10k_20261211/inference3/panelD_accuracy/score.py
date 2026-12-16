from pathlib import Path
from collections import Counter,defaultdict
import json,re,ast,csv,statistics as st
from functools import lru_cache
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
O=W/'panelD_accuracy'
with open('mapping.csv') as handle:
 historical={r['label']:r['historical'] for r in csv.DictReader(handle)}
def family(t):
 if t=='Unrecognized answer':return 'Other specified'
 return historical[t]
def save(file,rows):
 with open(file,'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def corrected(t):
 if t=='intraepithelial lymphocyte':return 'Other specified'
 if 'goblet cell' in t or t=='club cell':return 'Epithelial'
 if 'fibroblast cell' in t:return 'Stromal / muscle'
 return family(t)
@lru_cache(None)
def norm(t):return ' '.join(re.sub(r'[^\w\s-]',' ',t.casefold()).split())
gold=Counter();vocab={}
for split in ['train','validation','test']:
 for r in map(json.loads,(W/'chat/data/conversations'/f'{split}.jsonl').open()):
  if r['task']!='cell_type':continue
  t=r['expected'];assert vocab.setdefault(norm(t),t)==t
  if split=='test':gold[t]+=1
assert len(gold)==160 and sum(gold.values())==10000
save('mapping.csv',[dict(label=t,test_cells=gold[t],historical=family(t),family=corrected(t)) for t in sorted(vocab.values())])
pattern=re.compile(r'^\s*(?:the\s+)?(?:annotated\s+)?cell type\s*(?:is\b|:)\s*(.+?)\s*[,;.\n]\s*(?:and\s+)?(?:the\s+)?(?:annotated\s+)?tissue\b',re.I)
@lru_cache(None)
def parse(t):
 m=pattern.search(t)
 return norm(m.group(1)) if m else ''
def families(fn):
 c=Counter()
 for t,k in gold.items():c[fn(t)]+=k
 del c['Other specified'];assert len(c)==8
 return c
support=families(corrected);old=families(family)
print('Families',support,sum(support.values()),'changes',[(t,gold[t]) for t in gold if corrected(t)!=family(t)])
bad=Counter();other=Counter();results=[];recall=[]
for l in (O/'counts.jsonl').open():
 m,cp,n,s,items=json.loads(l);m=m.removesuffix('-scgpt') if hasattr(m,'removesuffix') else m[:-6]
 N=Counter();hit=Counter();A=Counter();B=Counter();fail=unknown=0
 for g,t,k in items:
  N[g]+=k;v=parse(t);label=vocab.get(v,'Unrecognized answer')
  if not v:bad[t]+=k;fail+=k
  if v not in vocab:other[v]+=k;unknown+=k
  if v==norm(g):hit[g]+=k
  if corrected(g)==corrected(label):A[corrected(g)]+=k
  if family(g)==family(label):B[family(g)]+=k
 assert N==gold
 row=dict(model=m,n=n,seed=s,checkpoint=cp)
 for fam,k in support.items():recall.append(dict(**row,family=fam,support=k,correct=A[fam],recall_pct=100*A[fam]/k))
 results.append(dict(**row,balanced_pct=100*st.mean(A[t]/k for t,k in support.items()),exact_pct=sum(hit.values())/100,exact_balanced_pct=100*st.mean(hit[t]/k for t,k in gold.items()),legacy_rule_pct=100*st.mean(B[t]/k for t,k in old.items()),unparsed=fail,unrecognized=unknown))
print('no parse',sum(bad.values()),'unrecognized',sum(other.values()),other.most_common(8))
for t,k in bad.most_common(8):print(k,t[:160])
assert len(results)==210
save('by_seed.csv',results);save('family_recall.csv',recall)
means=[]
for m in sorted(set(r['model'] for r in results)):
 for n in sorted(set(r['n'] for r in results)):
  rr=[r for r in results if r['model']==m and r['n']==n];assert sorted(r['seed'] for r in rr)==[0,1,2]
  out=dict(model=m,n=n)
  for key in ['balanced_pct','exact_pct','exact_balanced_pct','legacy_rule_pct']:
   a=[r[key] for r in rr];out[key]=st.mean(a);out['sd_'+key]=st.stdev(a)
  means.append(out)
  if n in [2220,1600000,12800000]:print(m,n,*[round(out[q],2) for q in ['balanced_pct','exact_pct','exact_balanced_pct','legacy_rule_pct']])
save('means.csv',means)
print('max change',max(abs(r['balanced_pct']-r['legacy_rule_pct']) for r in means))
