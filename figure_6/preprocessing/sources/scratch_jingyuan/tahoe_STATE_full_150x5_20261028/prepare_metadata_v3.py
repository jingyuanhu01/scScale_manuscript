from pathlib import Path
import json,time,hashlib
import numpy as np,pandas as pd,pyarrow.dataset as ds
W=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028');S=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026');D=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe100m')
def save(n,d):
 p=W/n;t=Path(str(p)+'.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
start=time.monotonic();T=pd.read_csv(S/'protocol_state_benchmark/state_panel_v5/conditions.csv');G=pd.read_csv(S/'groups.csv');C=G[G.kind=='control'].copy();C['state_role']='control';groups=pd.concat([T,C],ignore_index=True)
oldlookup=pd.read_csv(S/'sample_lookup.csv');samples=pd.read_csv(S/'samples.csv')
lookup=oldlookup.merge(samples[['plate','sample','dose','n_agents','unit']],on=['plate','sample'],validate='many_to_one');lookup=lookup[lookup.group_id.isin(C.group_id)|((lookup.dose==5)&(lookup.n_agents==1)&(lookup.unit=='uM'))].copy();assert set(lookup.group_id)==set(groups.group_id)
lookup=lookup.merge(T[['group_id','sample']].rename(columns={'sample':'selected_sample'}),on='group_id',how='left',validate='many_to_one');lookup=lookup[lookup.group_id.isin(C.group_id)|(lookup['sample']==lookup.selected_sample)].copy();assert set(lookup.group_id)==set(groups.group_id)
lookup.to_csv(W/'dose_correct_sample_lookup.csv',index=False)
bank=pd.read_parquet(S/'bank/selected_cells.parquet',columns=['group_id','group_cell_index','cell_hash']);oldtest=bank[(bank.group_cell_index>=750)&bank.group_id.isin(T.group_id)].cell_hash.to_numpy();ctrlhash=bank[bank.group_id.isin(C.group_id)].cell_hash.to_numpy()
cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'];parts=[]
filt=(ds.field('pass_filter')=='full')&ds.field('plate').isin(groups.plate.unique().tolist())&ds.field('sample').isin(lookup['sample'].unique().tolist())
for n,b in enumerate(ds.dataset(D/'metadata/obs_metadata.parquet').scanner(columns=cols,filter=filt,batch_size=500000).to_batches()):
 m=b.to_pandas()
 for k in cols:
  if k!='tscp_count':m[k]=m[k].astype(str)
 m=m.merge(lookup[['plate','sample','cell_name','cell_line','group_id']],validate='many_to_one');m['cell_hash']=pd.util.hash_pandas_object(m[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']],index=False).to_numpy(np.uint64)
 m=m[~m.group_id.isin(C.group_id)|m.cell_hash.isin(ctrlhash)][['group_id','cell_hash','tscp_count']].copy();parts.append(m)
 save('PROGRESS.json',dict(stage='DOSE_CORRECT_METADATA',batch=n,eligible_cells=sum(len(x) for x in parts),elapsed=time.monotonic()-start));print('BATCH',n,len(m),flush=True)
m=pd.concat(parts,ignore_index=True);del parts
assert m.cell_hash.is_unique
actual=m.groupby('group_id').size();expected=groups.set_index('group_id').n_cells.copy();expected.loc[C.group_id]=750;assert np.array_equal(actual.reindex(expected.index),expected)
m['legacy_test']=m.cell_hash.isin(oldtest);m=m.sort_values(['group_id','legacy_test','cell_hash'],ascending=[True,False,True]);m['within_group']=m.groupby('group_id').cumcount();m=m.merge(groups[['group_id','state_role']],validate='many_to_one');m['cell_role']=np.where(m.state_role=='control','control',np.where(m.within_group<250,'evaluation',m.state_role))
m=m[m.cell_role.isin(['control','evaluation','pilot','acquisition'])].copy();m['row']=np.arange(len(m));assert m.cell_hash.is_unique
validold=m[m.cell_role=='evaluation'].legacy_test.sum();counts=m.cell_role.value_counts().to_dict();counts={k:int(v) for k,v in counts.items()};assert counts['pilot']==1998239 and counts['acquisition']==5948510 and counts['evaluation']==2651750 and counts['control']==157500
# Recompute depth normalization from pure-dose cells, independent of outcomes.
# Metadata-only medians include all admitted cells above, before downstream model access.
rho=np.minimum(1,1000/m.groupby('group_id').tscp_count.median());groups['rho']=groups.group_id.map(rho);groups.to_csv(W/'groups.csv',index=False)
plan=W/'plan_dose_correct';plan.mkdir(exist_ok=True);files=[]
for j,a in enumerate(range(0,len(m),500000)):
 p=plan/f'uids_{j:04d}.parquet';m.iloc[a:a+500000].to_parquet(p,index=False);files.append(str(p))
receipt=dict(status='PASS_DOSE_CORRECT_UID_MANIFEST',counts=counts,unique_cells=len(m),files=files,preserved_valid_old_evaluation_cells=int(validold),replaced_wrong_dose_evaluation_cells=int(2651750-validold),train_test_disjoint=True,all_treated_cells_5uM=True,expression_ready=False,SE_ready=False,elapsed=time.monotonic()-start)
save('METADATA_READY.json',receipt);print('READY',receipt,flush=True)
