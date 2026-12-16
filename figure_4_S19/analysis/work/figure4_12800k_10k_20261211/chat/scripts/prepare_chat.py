from chat_common import *
import numpy as np
import conversations
assert read(W/'data/cohort/COMPLETE.json')['status']=='PASS'
conversations.main()
asset=B.parent/'geneformer_shared_chat/assets/mistral.json';a=read(asset)
assert a['status']=='PASS'
for f,h in a['files'].items():assert sha(Path(a['path'])/f)==h, f
print('MISTRAL_ASSETS_VERIFIED',flush=True)
for enc in ['scvi','scgpt']:
 root=B/'encoders'/enc;specs=read(root/'alignment/checkpoints.json');heads=read(root/'alignment/head_runs.json');proof={}
 assert len(specs)==60
 for i in range(60):
  f=root/f'outputs/aligned/checkpoint_{i:02d}.npy';m=read(f.with_suffix('.json'));assert m['status']=='PASS' and sha(f)==m['sha256']
  assert m['cohort_sha256']==sha(W/'data/cohort/cells.parquet')
  h=read(root/'alignment/runs/heads_v1'/heads[i]['run_id']/'COMPLETE.json');assert h['status']=='PASS'
  v=np.load(f,mmap_mode='r');assert v.shape==(23000,768) and np.isfinite(v).all()
  proof[str(f.resolve())]=m['sha256']
 for i,n in zip([0,12,27],[2220,35520,888000]):assert specs[i]['n_cells']==n and specs[i]['sampling_seed']==0
 receipt=root/'outputs/features_complete.json';write(receipt,dict(status='PASS',checkpoints=60,aligned_hashes=proof,cohort_sha256=sha(W/'data/cohort/cells.parquet')))
 cfg=read(B/f'chat/configs/mistral-{enc}.json');out=D/f'runs/mistral-{enc}'
 identity=out/'run_identity.json'
 if identity.exists():assert read(identity)==cfg
 else:write(identity,cfg)
 for name,src in {'data/conversations':D/'data/conversations','outputs/aligned':root/'outputs/aligned','outputs/features_complete.json':receipt,'assets/mistral.json':asset}.items():link(out/name,src)
 write(D/f'{enc}_READY.json',dict(status='PASS',features_receipt_sha256=sha(receipt),cohort_sha256=cfg['cohort_sha256'],asset_receipt_sha256=sha(asset)))
 print('ENCODER_READY',enc,flush=True)
write(D/'PREPARED.json',dict(status='PASS',cohort_sha256=sha(W/'data/cohort/cells.parquet'),conversations_sha256=sha(D/'data/conversations/COMPLETE.json'),families=['scvi','scgpt']))
event('chat_preparation_passed',encoders=['scvi','scgpt'],checkpoints_each=60,test_cells=10000)
