from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd,pyarrow.dataset as ds
W=Path(__file__).resolve().parent
R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_matched_stratified_20261027');R.mkdir(exist_ok=True)
P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_pilot/expanded_20x20_20261025')
F=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026')
O=W.parent/'tahoe_small_STATE_6x6_20x20_20261027'
D=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
def rank(x):return hashlib.sha256(('matched20261027|'+str(x)).encode()).hexdigest()
assert not (W/'PANEL.json').exists(),'Frozen panel already exists'
G=pd.read_csv(P/'groups.csv');old=G[(G.plate=='plate6')&(G.kind=='treated')].sort_values(['cell_name','drug']).reset_index(drop=True);tl=sorted(old.cell_name.unique());td=sorted(old.drug.unique());pilot=np.load(O/'pilot.npy')
c=pd.read_csv(F/'all_condition_counts.csv');ctrl=c[(c.plate=='plate6')&(c.drug=='DMSO_TF')].groupby(['cell_name','cell_line'],as_index=False).n_cells.sum();ctrl=ctrl[ctrl.n_cells>=1000]
t=c[(c.plate=='plate6')&(c.dose==5)&(c.n_agents==1)&(c.unit=='uM')&(c.n_cells>=1000)&(c.drug!='DMSO_TF')].copy();t=t[t.cell_name.isin(ctrl.cell_name)].sort_values(['n_cells','sample'],ascending=[False,True]).drop_duplicates(['cell_name','drug'])
# Additional identities chosen only from cell counts and stable metadata hashes.
coverage=t[t.drug.isin(td)].groupby('cell_name').drug.nunique();newlines=sorted([x for x in coverage[coverage>=5].index if x not in tl],key=lambda x:(-int(coverage[x]),rank(x)))[:5];assert len(newlines)==5
alllines=tl+newlines
coverage=t[t.cell_name.isin(alllines)].groupby('drug').cell_name.nunique();newdrugs=sorted([x for x in coverage[coverage>=10].index if x not in td],key=lambda x:(-int(coverage[x]),rank(x)))[:10];assert len(newdrugs)==10,(len(newdrugs),coverage.sort_values().tail(15))
alldrugs=td+newdrugs
add=t[t.cell_name.isin(alllines)&t.drug.isin(alldrugs)&(~t.cell_name.isin(tl)|~t.drug.isin(td))].copy().sort_values(['cell_name','drug']);n_pairs=400+len(add)
old['pair_id']=np.arange(400);old['pilot']=pilot;old['role']='train';old.loc[pilot,'role']='A'
# Hold out 10% of non-pilot pairs; retain every training identity.
e=old.loc[~pilot,'pair_id'].tolist();e=sorted(e,key=lambda i:rank(old.loc[i,'cell_name']+'|'+old.loc[i,'drug']));b=e[:36];old.loc[b,'role']='B'
train=old[old.role!='B'];assert train.cell_name.nunique()==20 and train.drug.nunique()==20
old['source_group']=old.group_id
add=add.assign(pair_id=np.arange(400,n_pairs),pilot=False,source_group=-1)
add['role']=np.where(add.cell_name.isin(newlines),np.where(add.drug.isin(newdrugs),'E','D'),'C')
conds=pd.concat([old[['pair_id','cell_name','cell_line','drug','pilot','role','source_group']],add[['pair_id','cell_name','cell_line','drug','pilot','role','source_group']]],ignore_index=True)
conds['line_index']=conds.cell_name.map({v:i for i,v in enumerate(alllines)});conds['drug_index']=conds.drug.map({v:i for i,v in enumerate(alldrugs)});conds.to_csv(W/'conditions.csv',index=False)
# Stable per-condition cell allocation: original 200-cell reserve plus 50 more held-out cells.
ix=np.stack([np.random.default_rng(70000+int(g)).permutation(1000) for g in old.source_group]);np.save(W/'train_rows.npy',ix[:,200:950]);np.save(W/'test_rows.npy',np.c_[ix[:,:200],ix[:,950:]])
assert all(not set(a)&set(b) for a,b in zip(np.load(W/'train_rows.npy'),np.load(W/'test_rows.npy')))
# Added test-only groups and new-line controls are extracted from native data.
newctrl=ctrl[ctrl.cell_name.isin(newlines)].copy();newctrl['drug']='DMSO_TF';newctrl['pair_id']=np.arange(n_pairs,n_pairs+5);newctrl['role']='control'
lookup=pd.concat([add[['pair_id','cell_name','cell_line','drug']],newctrl[['pair_id','cell_name','cell_line','drug']]])
lookup=lookup.merge(c[c.plate=='plate6'][['sample','cell_name','cell_line','drug']].drop_duplicates(),on=['cell_name','cell_line','drug'],validate='one_to_many');lookup.to_csv(W/'lookup.csv',index=False)
f=(ds.field('plate')=='plate6')&(ds.field('pass_filter')=='full')&ds.field('sample').isin(lookup['sample'].unique().tolist())&ds.field('cell_name').isin(alllines)
cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'];parts=[]
for batch in ds.dataset(D/'metadata/obs_metadata.parquet').scanner(columns=cols,filter=f,batch_size=250000).to_batches():
 z=batch.to_pandas();z['cell_name']=z.cell_name.astype(str);z['cell_line']=z.cell_line.astype(str);z=z.merge(lookup[['sample','cell_name','cell_line','pair_id']],on=['sample','cell_name','cell_line']);parts.append(z)
z=pd.concat(parts,ignore_index=True);z['cell_uid']=z[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].astype(str).agg('|'.join,axis=1);assert z.cell_uid.is_unique
z=z.sort_values('cell_uid').groupby('pair_id',group_keys=False).sample(n=1000,random_state=20261027).sort_values(['pair_id','cell_uid']);z['slot']=z.groupby('pair_id').cumcount();rho=np.minimum(1,1000/z.groupby('pair_id').tscp_count.median());z['rho']=z.pair_id.map(rho);z=z[z.slot<np.where(z.pair_id<n_pairs,250,750)].copy();assert len(z)==len(add)*250+5*750
z.to_parquet(R/'new_cells.parquet',index=False)
# Save manifests for every cached treated/control cell used by the rerun.
m=pd.read_parquet(P/'cells.parquet');m=m[m.plate=='plate6'].merge(old[['source_group','pair_id']],left_on='group_id',right_on='source_group');m.to_parquet(R/'cached_cell_uids.parquet',index=False)
ctrlids=G[(G.plate=='plate6')&(G.kind=='control')].set_index('cell_name').group_id
pd.read_parquet(P/'cells.parquet').query('plate=="plate6"').loc[lambda q:q.group_id.isin(ctrlids)].to_parquet(R/'cached_control_uids.parquet',index=False)
np.save(W/'pilot.npy',pilot);np.save(W/'eligible.npy',~old.role.eq('B').to_numpy())
import shutil
for name in ['architecture.json','chemical_svd.npy']:shutil.copy(O/name,W/name)
shutil.copy(P/'genes.csv',W/'genes.csv')
S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1');shutil.copy(S/'data/SE_GENE_VOCABULARY.csv',W/'SE_GENE_VOCABULARY.csv');shutil.copy(S/'plan/RAW_CONTROL_SOURCE_SHARDS.json',W/'raw_shards.json')
config=dict(n_pairs=n_pairs,training_drugs=td,training_lines=tl,new_drugs=newdrugs,new_lines=newlines,pilot_pairs=36,pilot_cells=9000,eligible_pairs=364,protected_B_pairs=b,additional_cells=100000,acquisition_block=250,acquisition_steps=400,cap_per_pair=750,training_pool_cells=364*750,evaluation_pairs_by_class=conds[conds.role!='train'].role.value_counts().to_dict(),evaluation_cells_per_pair=250,controls_per_line=750,global_information='equal weight per fixed A-E pair; no dynamic stratification of primary endpoint',strict_seen_subgroups='secondary exposure-aware diagnostics; fixed primary groups retained',repeats=2,random_orders_per_repeat=2,cell_sampling='fixed reserve; seed-specific permutation of the same750-cell pool; identical across methods',selection_uses_expression=False,additional_data_source='plate6; original normalized cache plus matched new test-only extraction',model='same official STATE SE-input/gene-output variant as first run',iterpert_response_kernel='predicted gene-response, same variant as first run',evaluation_steps=[0]+list(range(10,401,10)),secondary_steps=[0,100,200,300,400],phase2_updates=20,replay_new_fraction=.25,no_validation_or_test_tuning=True)
(W/'PANEL.json').write_text(json.dumps(config,indent=2));print(json.dumps(config,indent=2),flush=True)
