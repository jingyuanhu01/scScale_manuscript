import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from chat_common import *
import numpy as np
from concurrent.futures import ThreadPoolExecutor
root=B/'encoders/geneformer'
heads=read(root/'alignment/head_runs.json')
specs=read(root/'alignment/checkpoints.json')
cohort=sha(W/'data/cohort/cells.parquet')
assert len(heads)==len(specs)==60 and read(B/'GENEFORMER_READY.json')['cohort_sha256']==sha(W/'data/cohort/COMPLETE.json')
assert read(D/'PREPARED.json')['cohort_sha256']==cohort
conv=D/'data/conversations'
assert sha(conv/'COMPLETE.json')==read(D/'PREPARED.json')['conversations_sha256']
for name in ['train.jsonl','validation.jsonl','evaluation_subsets.json']:assert sha(conv/name)==read(conv/'COMPLETE.json')['files'][name]
def verify(i):
 p=root/f'outputs/aligned/checkpoint_{i:02d}.npy'
 m=read(p.with_suffix('.json'))
 h=root/'alignment/runs/heads_v1'/heads[i]['run_id']
 z=read(h/'COMPLETE.json')
 assert z['status']==m['status']=='PASS' and z['steps']==2000 and z['run']['model_id']==specs[i]['model_id']
 assert m['cohort_sha256']==cohort and m['head_sha256']==sha(h/'best_head.pt') and m['sha256']==sha(p)
 a=np.load(p,mmap_mode='r')
 assert a.shape==(23000,768) and np.isfinite(a).all()
 return str(p.resolve()),m['sha256']
with ThreadPoolExecutor(4) as pool: proof=dict(pool.map(verify,range(60)))
receipt=root/'outputs/features_complete.json'
write(receipt,dict(status='PASS',checkpoints=60,aligned_hashes=proof,cohort_sha256=cohort))
for i,n in zip([0,12,27],[2220,35520,888000]):assert specs[i]['n_cells']==n and specs[i]['sampling_seed']==0
for family in ['mistral','qwen','gpt-oss','phi','llama']:
 cfg=read(D/f'runs/{family}-scvi/run_identity.json')
 assert cfg['cohort_sha256']==cohort and cfg['plan_sha256']==sha(B/'PLAN.json')
 cfg['identity']['encoder']='Geneformer'
 cfg['features_sha256']=sha(receipt)
 out=D/f'runs/{family}-geneformer'
 audit=read(D/('TOKEN_AUDIT.json' if family=='mistral' else family+'_READY.json'))
 assert audit['status']=='PASS'
 if family=='mistral':
  asset=B.parent/'geneformer_shared_chat/assets/mistral.json'
  assert sha(asset)==read(D/'scvi_READY.json')['asset_receipt_sha256']
  link(out/'assets/mistral.json',asset)
 else:assert sha(Path(cfg['asset_dir'])/'COMPLETE.json')==audit['asset_receipt_sha256']
 for dest,src in [('data/conversations',conv),('outputs/aligned',root/'outputs/aligned'),('outputs/features_complete.json',receipt)]:link(out/dest,src)
 identity=out/'run_identity.json'
 if identity.exists():assert read(identity)==cfg
 else:write(identity,cfg)
write(D/'geneformer_READY.json',dict(status='PASS',cohort_sha256=cohort,features_receipt_sha256=sha(receipt)))
event('geneformer_chat_ready',banks=60,heads=60,steps=2000)
print('GENEFORMER_CHAT_READY')
