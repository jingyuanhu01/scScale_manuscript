"""Aggregate three original-LoRA seeds and check against Figure 4."""
import sys,csv,json,math,re
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
base=Path(__file__).resolve().parent
source=base.parent/'figure_4_S19'
@lru_cache(None)
def norm(s):return ' '.join(re.sub(r'[^\w\s-]',' ',s.casefold()).split())

pattern=re.compile(r'^\s*(?:the\s+)?(?:annotated\s+)?cell type\s*(?:is\b|:)\s*(.+?)\s*[,;.\n]\s*(?:and\s+)?(?:the\s+)?(?:annotated\s+)?tissue\b',re.I)
suffix=re.compile(r'^\s*(?:of origin\s*)?(?:is\b|:)\s*(.+?)\s*[,;.\n]\s*(?:and\s+)?(?:the\s+)?(?:sample\s+|annotated\s+)?disease(?:\s+annotation)?\s*(?:is\b|:)\s*(.*)$',re.I|re.S)
@lru_cache(None)
def parse(t):
 t=t.lstrip("> ").strip();a=pattern.match(t);b=suffix.match(t[a.end():]) if a else None
 tissue=re.match(r'^\s*(?:is\b|:)\s*(.+?)[,;.]*$',t[a.end():],re.I) if a and not b else None
 return norm(a[1]) if a else '',norm(b[1]) if b else (norm(tissue[1]) if tissue else ''),norm(b[2]) if b else ''

scores={(int(r['n']),int(r['seed'])):r for r in csv.DictReader(open(source/'data/accuracy.csv')) if r['pair']=='mistral-scgpt'}
tasks=['cell','tissue','disease']
levels=[2220,35520,1600000,12800000]
out=Counter(); seen=set()
for line in open(sys.argv[1]):
    if 'mistral-scgpt' not in line[:80]:continue
    pair,cp,n,seed,rows=json.loads(line)
    if n not in levels:continue
    assert pair=='mistral-scgpt' and (n,seed) not in seen
    seen.add((n,seed))
    assert sum(k for g,t,k in rows)==10000
    counts=Counter()
    for g,t,k in rows:
        for task,truth,pred in zip(tasks,g,parse(t)):
            counts[task,truth,pred]+=k
    for task in tasks:
        hit=sum(k for (a,b,c),k in counts.items() if a==task and norm(b)==c)
        assert math.isclose(hit/100,float(scores[n,seed][task]))
    for key,k in counts.items():out[(n,)+key]+=k
assert seen=={(n,s) for n in levels for s in range(3)}
with open(base/'data/confusion.csv','w') as h:
    w=csv.writer(h,lineterminator='\n');w.writerow(['n','task','reference','prediction','count'])
    for key,k in sorted(out.items()):w.writerow([*key,k])
for task in tasks:
    z=Counter()
    for (n,a,b,c),k in out.items():
        if a==task and n==levels[0]:z[b]+=k
    print(task,len(z),z.most_common(9))
