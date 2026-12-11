from pathlib import Path
import json,time,hashlib,shutil
import numpy as np,pandas as pd,pyarrow.dataset as ds
W=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028');S=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026');D=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe100m');W.mkdir(exist_ok=True);(W/'plan').mkdir(exist_ok=True)
def save(name,x):
 p=W/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
start=time.monotonic();T=pd.read_csv(S/'protocol_state_benchmark/state_panel_v5/conditions.csv');G=pd.read_csv(S/'groups.csv');C=G[G.kind=='control'].copy();C['state_role']='control';T=pd.concat([T,C],ignore_index=True)
T.to_csv(W/'groups.csv',index=False);lookup=pd.read_csv(S/'sample_lookup.csv');lookup=lookup[lookup.group_id.isin(T.group_id)]
bank=pd.read_parquet(S/'bank/selected_cells.parquet',columns=['group_id','group_cell_index','cell_hash']);treated=set(T[T.kind=='treated'].group_id);train=set(T[T.state_role.isin(['pilot','acquisition'])].group_id);pilot=set(T[T.state_role=='pilot'].group_id);ctrl=set(C.group_id)
evalhash=bank[bank.group_id.isin(treated)&(bank.group_cell_index>=750)].cell_hash.to_numpy();ctrlhash=bank[bank.group_id.isin(ctrl)].cell_hash.to_numpy();assert len(evalhash)==10607*250 and len(ctrlhash)==157500
assert len(set(evalhash))==len(evalhash)
keys=['plate','sample','BARCODE_SUB_LIB_ID','cell_line'];cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'];counts={};allhash=[];partcounts=[]
filt=(ds.field('pass_filter')=='full')&ds.field('plate').isin(T.plate.unique().tolist())&ds.field('sample').isin(lookup['sample'].unique().tolist())
for n,b in enumerate(ds.dataset(D/'metadata/obs_metadata.parquet').scanner(columns=cols,filter=filt,batch_size=500000).to_batches()):
 m=b.to_pandas()
 for k in cols:
  if k!='tscp_count':m[k]=m[k].astype(str)
 m=m.merge(lookup[['plate','sample','cell_name','cell_line','group_id']],validate='many_to_one')
 if len(m)==0:continue
 m['cell_hash']=pd.util.hash_pandas_object(m[keys],index=False).to_numpy(np.uint64)
 ev=m.cell_hash.isin(evalhash);ct=m.cell_hash.isin(ctrlhash);tr=m.group_id.isin(train)&~ev
 m=m[ev|ct|tr].copy();m['cell_role']=np.where(m.cell_hash.isin(ctrlhash),'control',np.where(m.cell_hash.isin(evalhash),'evaluation',np.where(m.group_id.isin(pilot),'pilot','acquisition')))
 m=m.merge(T[['group_id','state_role','rho','drug']],validate='many_to_one')
 assert m.cell_hash.is_unique
 path=W/'plan'/f'uids_{n:04d}.parquet';m.to_parquet(path,index=False)
 for (g,r),v in m.groupby(['group_id','cell_role']).size().items():counts[(int(g),r)]=counts.get((int(g),r),0)+int(v)
 allhash.append(m.cell_hash.to_numpy());partcounts.append(dict(file=str(path),cells=len(m)));save('PROGRESS.json',dict(stage='METADATA',batch=n,selected_cells=sum(x['cells'] for x in partcounts),elapsed=time.monotonic()-start));print('METADATA',n,len(m),flush=True)
for r in T.itertuples():
 g=int(r.group_id)
 if r.kind=='control':assert counts.get((g,'control'),0)==750
 else:
  assert counts.get((g,'evaluation'),0)==250
  if g in train:assert counts.get((g,'pilot' if g in pilot else 'acquisition'),0)==int(r.n_cells)-250
h=np.concatenate(allhash);assert len(np.unique(h))==len(h)
summary={r:sum(v for (g,k),v in counts.items() if k==r) for r in ['pilot','acquisition','evaluation','control']}
assert summary['pilot']==1998239 and summary['acquisition']==5948510
save('METADATA_READY.json',dict(status='PASS_UID_MANIFEST',counts=summary,unique_cells=len(h),parts=partcounts,preserved_original_evaluation_UIDs=True,training_evaluation_disjoint=True,elapsed=time.monotonic()-start,expression_extracted=False,SE_embeddings_ready=False))
print('READY',summary,flush=True)
