from pathlib import Path
import hashlib,json,numpy as np,torch
from transformers import AutoModel,AutoTokenizer
B=Path.cwd();J=B.parents[2]
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
V=W/'inference3';O=W/'panelC_text12';O.mkdir(exist_ok=True)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
d=json.loads((V/'inputs.json').read_text());design=sha(V/'inputs.json')
test=W/'chat/data/conversations/test.jsonl';assert sha(test)==d['test']
gold={i:{} for i in d['ids']}
for l in test.open():
 a=json.loads(l);i=a['cell_index']
 if i in gold:gold[i][a['task']]=a['expected']
assert len(gold)==10000
ref=['The annotated cell type is {cell_type}, the annotated tissue is {tissue}, and the sample disease annotation is {disease}.'.format(**gold[i]) for i in d['ids']]
print('example',ref[0])
asset=dict(minilm='@ROOT@/assets/minilm',minilm_revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41')
tok=AutoTokenizer.from_pretrained(asset['minilm'],local_files_only=True)
net=AutoModel.from_pretrained(asset['minilm'],local_files_only=True).eval().requires_grad_(False)
cache={}
@torch.inference_mode()
def encode(text):
 unseen=sorted(set(text)-cache.keys(),key=lambda t:(len(t),t))
 for k in range(0,len(unseen),96):
  b=unseen[k:k+96];x=tok(b,padding=True,truncation=False,return_tensors='pt')
  assert x.input_ids.shape[1]<=256
  h=net(**x).last_hidden_state.float();m=x.attention_mask
  v=torch.nn.functional.normalize((h*m[:,:,None]).sum(1)/m.sum(1)[:,None],dim=1).numpy()
  assert np.isfinite(v).all()
  for t,z in zip(b,v):cache[t]=len(cache),z.copy()
 return np.array([cache[t][0] for t in text],dtype='int32')
R=encode(ref);records=[];idx=[]
for pair,best in d['pairs'].items():
 enc=pair.rsplit('-',1)[1];root=V/pair
 assert json.loads((root/'generated.json').read_text())['status']=='PASS'
 for cp,(n,seed) in enumerate(d['meta'][enc]):
  p=[];ids=[]
  for start in range(0,10000,d['chunk']):
   z=json.loads((root/f'cp{cp:02d}/{start:05d}.json').read_bytes())
   assert z['design']==design and z['best']==best and z['cp']==cp and z['pair']==pair and list(z['n_seed'])==[n,seed]
   ids+=z['ids'];p+=z['pred']
  assert ids==d['ids'] and len(p)==10000
  idx.append(encode([s if s.strip() else '' for s in p]))
  records.append(dict(pair=pair,n=n,seed=seed,cp=cp,empty=sum(not s.strip() for s in p)))
  if cp%10==0:print(pair,cp,len(cache),records[-1])
assert len(records)==630
np.savez(O/'paired.npz',ref=R,pred=np.stack(idx),vectors=np.stack([v for _,v in cache.values()]),ids=d['ids'])
(B/'index.json').write_text(json.dumps(dict(rows=records,design=design,encoder=asset['minilm_revision'],unique=len(cache))))
print('DONE',len(cache))
