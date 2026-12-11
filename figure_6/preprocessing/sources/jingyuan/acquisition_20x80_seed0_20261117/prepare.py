from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,time,os
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;cfg=json.loads((H/'MANIFEST.json').read_text());R=Path(cfg['output']);P=Path(cfg['pilot_data']);S=Path(cfg['source']);old=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112/cells');torch.set_num_threads(4)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
verified=json.loads((Path(cfg['pilot_code'])/'CONVERGENCE_VERIFIED.json').read_text())
for name in cfg['models']:assert sha(P/name/'convergence/pilot.pt')==verified['models'][name]['sha256']
assert (S/'DATA_READY.json').exists()
t=pd.read_csv(S/'conditions.csv');t.to_csv(H/'conditions.csv',index=False);np.save(R/'line_index.npy',t.line_index.to_numpy());np.save(R/'drug_index.npy',t.drug_index.to_numpy());assert len(t)==1600 and np.array_equal(t.pair_id,np.arange(1600));split=pd.read_parquet(P/'split_manifest.parquet');held=pd.read_parquet(S/'heldout_uids.parquet');assert split.cell_uid.is_unique and held.cell_uid.is_unique and len(held)==400000
train=split[split.split=='pilot_training'];pilot_ids=np.sort(train.pair_id.unique());assert len(train)==153338 and len(pilot_ids)==144
blocked=set(held.cell_uid)|set(train.cell_uid);pilot_set=set(pilot_ids)
def process(j):
 rng=np.random.default_rng(cfg['data_seed']+100000+int(j))
 if j in pilot_set:
  q=split[(split.pair_id==j)&(split.split=='acquisition')].copy();source=old/f'p{j:03d}.npy';rows=q.source_row.to_numpy()
 else:
  q=pd.read_parquet(S/'orders'/f'p{j:03d}.parquet');q=q[q.role=='training'].sort_values('array_row').copy();source=S/'normalized'/f'p{j:03d}.npy';rows=q.array_row.to_numpy();assert np.array_equal(rows,np.arange(len(q)))
 arr=np.load(source,mmap_mode='r');assert arr.shape[1]==1977 and len(rows)>0 and rows.max()<len(arr)
 order=rng.permutation(len(q));q=q.iloc[order];rows=rows[order];assert q.cell_uid.is_unique and not set(q.cell_uid)&blocked
 np.save(R/'pools'/f'order_{j:04d}.npy',rows)
 ledger=pd.DataFrame({'pair_id':j,'pool_position':np.arange(len(q)),'source_row':rows,'cell_uid':q.cell_uid.to_numpy()})
 return dict(pair_id=j,path=str(source),cells=len(q),order_file=str(R/'pools'/f'order_{j:04d}.npy')),ledger
with ThreadPoolExecutor(max_workers=16) as ex:res=list(ex.map(process,range(1600)))
pools=[r[0] for r in res];ledger=pd.concat([r[1] for r in res],ignore_index=True);assert ledger.cell_uid.is_unique and not set(ledger.cell_uid)&blocked
ledger.to_parquet(R/'acquisition_uid_ledger.parquet',index=False);train[['pair_id','cell_uid']].to_parquet(R/'pilot_uid_ledger.parquet',index=False)
counts=np.bincount(train.pair_id,minlength=1600);np.save(R/'initial_counts.npy',counts);np.save(R/'available.npy',np.array([p['cells'] for p in pools]));(R/'pools.json').write_text(json.dumps(pools,indent=2))
li=t.line_index.to_numpy();di=t.drug_index.to_numpy();oldl=np.unique(li[pilot_ids]);oldd=np.unique(di[pilot_ids]);rng=np.random.default_rng(cfg['data_seed']);lines=np.r_[oldl,rng.permutation(np.setdiff1d(np.arange(20),oldl))];drugs=np.r_[oldd,rng.permutation(np.setdiff1d(np.arange(80),oldd))];panels={}
for nl,nd in cfg['panels']:
 ids=np.flatnonzero(np.isin(li,lines[:nl])&np.isin(di,drugs[:nd]));assert len(ids)==nl*nd and set(pilot_ids)<=set(ids)
 capacity=int(sum((pools[j]['cells']//250)*250 for j in ids));assert capacity>=cfg['budget_cells'];key=f'{nl}x{nd}';panels[key]={'lines':lines[:nl].tolist(),'drugs':drugs[:nd].tolist(),'pair_ids':ids.tolist(),'pairs':len(ids),'full_batch_capacity':capacity,'eligible_cells':sum(pools[j]['cells'] for j in ids)}
(R/'panels.json').write_text(json.dumps(panels,indent=2));(H/'panels.json').write_text(json.dumps(panels,indent=2))
# Freeze policy similarities once using the shared trained PRnet pilot, never online predictions or test outcomes.
from prnet_models import native_model
m=native_model(cfg['data_seed']);m.load_state_dict(torch.load(P/'PRnet/convergence/pilot.pt',map_location='cpu',weights_only=False)['model']);m.eval();ctrl=torch.from_numpy(np.load(P/'controls_expression.npy'));chem=torch.from_numpy(np.load(S/'chemical.npy'))
with torch.inference_mode():
 zero=m.CombAdaptor(torch.zeros(20,32));ce=m.encoder(torch.cat([ctrl.mean(1),zero],1)).numpy();de=m.CombAdaptor(chem).numpy()
def cosine(a):a=a.astype(float);return a/np.linalg.norm(a,axis=1,keepdims=True)
ce=cosine(ce);de=cosine(de);sc=(ce@ce[oldl].T).min(1);sd=(de@de[oldd].T).min(1);zold=np.load(Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_multisize_seed0_20261117')/'frozen_policy_features.npz');assert np.allclose(sc,zold['similarity_cell'],rtol=0,atol=1e-6);assert np.allclose(sd[:60],zold['similarity_drug'],rtol=0,atol=1e-6);sc=zold['similarity_cell'].copy();sd[:60]=zold['similarity_drug'];ce=zold['cell_embedding'].copy();de[:60]=zold['drug_embedding'];np.savez(R/'frozen_policy_features.npz',cell_embedding=ce,drug_embedding=de,similarity_cell=sc,similarity_drug=sd)
# Evaluation references are isolated from acquisition code; fixed1600x250 cells, same1977gene order.
test=np.load(S/'test.npy',mmap_mode='r');assert test.shape==(1600,250,1977)
with ThreadPoolExecutor(max_workers=16) as ex:means=list(ex.map(lambda j:np.asarray(test[j],dtype=np.float64).mean(0),range(1600)))
truth=np.stack(means);assert np.max(np.abs(truth[:1200]-np.load(Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')/'reference.npz')['means']))<1e-5;np.save(R/'evaluation_means.npy',truth)
receipt={'status':'ready','training_cells':len(train),'pilot_pairs':144,'pool_cells':len(ledger),'holdout_cells':len(held),'pool_pilot_overlap':0,'pool_holdout_overlap':0,'unique_pool_uids':True,'panels':{k:{q:v[q] for q in ['pairs','eligible_cells','full_batch_capacity']} for k,v in panels.items()},'pilot_sha256':{n:verified['models'][n]['sha256'] for n in cfg['models']},'split_sha256':sha(P/'split_manifest.parquet'),'acquisition_ledger_sha256':sha(R/'acquisition_uid_ledger.parquet'),'features_sha256':sha(R/'frozen_policy_features.npz'),'holdout_uid_sha256':sha(S/'heldout_uids.parquet'),'time':time.time()};(H/'READY.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))

assert np.array_equal(chem.numpy()[:60],np.load(P/'chemical.npy'))
zold=np.load(Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_multisize_seed0_20261117')/'frozen_policy_features.npz')
assert np.allclose(sc,zold['similarity_cell'],rtol=0,atol=1e-12)
assert np.allclose(sd[:60],zold['similarity_drug'],rtol=0,atol=1e-12)
