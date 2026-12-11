from pathlib import Path
import json,hashlib,sys,time
import numpy as np,pandas as pd,pyarrow.dataset as ds,pyarrow as pa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/structured_batches_pilot_20261120'); R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/structured_batches_pilot_20261120'); B=H.parent
A=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_20x80_seed0_20261117'); P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/pilot_half_prnet_state_20261117'); M=B/'tahoe_full_panel_20drug_10line_20261026'
pa.set_cpu_count(4);pa.set_io_thread_count(4)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
seed=20261120;rng=np.random.default_rng(seed)
old=pd.read_csv(A/'source/conditions.csv'); pilot=old[old.pilot];pl=set(pilot.cell_name);pdg=set(pilot.drug);assert len(pl)==4 and len(pdg)==36 and len(pilot)==144
verified=json.loads((B/'pilot_half_prnet_state_20261117/CONVERGENCE_VERIFIED.json').read_text()); checkpoint_hashes={}
for model in ['PRnet','STATE']:
 checkpoint_hashes[model]=sha(P/model/'convergence/pilot.pt');assert checkpoint_hashes[model]==verified['models'][model]['sha256']
sys.path.insert(0,str(M/'bank/pythonlibs'));from rdkit import Chem
meta=pd.read_csv(M/'drugs.csv');lookup={str(r.drug).strip().casefold():r.canonical_smiles for r in meta.itertuples()}
g=pd.read_csv(M/'all_condition_counts.csv');q=g[(g.plate=='plate6')&(g.n_agents==1)].copy();valid={d for d in q.drug.dropna().unique() if isinstance(lookup.get(d.strip().casefold()),str) and Chem.MolFromSmiles(lookup[d.strip().casefold()]) is not None}
controls=pd.read_csv('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028/groups.csv');ctrl=controls[(controls.kind=='control')&(controls.plate=='plate6')&(controls.n_cells>=750)].copy();q=q[q.drug.isin(valid)&q.cell_name.isin(ctrl.cell_name)].copy();assert not q.duplicated(['cell_name','drug']).any()
lines=sorted(pl)+sorted(set(q.cell_name)-pl);drugs=sorted(pdg)+sorted(set(q.drug)-pdg);q=q.sort_values(['cell_name','drug']).reset_index(drop=True);q['pair_id']=np.arange(len(q));q['line_index']=q.cell_name.map({v:i for i,v in enumerate(lines)});q['drug_index']=q.drug.map({v:i for i,v in enumerate(drugs)});q['family']=q.cell_name.isin(pl).map({True:'old',False:'new'})+'x'+q.drug.isin(pdg).map({True:'old',False:'new'});q['eligible']=q.n_cells>=750
oldmap=old[['pair_id','cell_name','drug']].rename(columns={'pair_id':'legacy_pair_id'});q=q.merge(oldmap,on=['cell_name','drug'],how='left',validate='one_to_one');assert len(q)==len(lines)*len(drugs);assert q[q.family=='oldxold'].eligible.all()
oldready=json.loads((B/'acquisition_20x80_seed0_20261117/READY.json').read_text());assert sha(A/'acquisition_uid_ledger.parquet')==oldready['acquisition_ledger_sha256'];assert sha(A/'source/heldout_uids.parquet')==oldready['holdout_uid_sha256'];assert sha(P/'split_manifest.parquet')==oldready['split_sha256']
mp=q.dropna(subset=['legacy_pair_id']).set_index('legacy_pair_id').pair_id.to_dict();assert len(mp)==1600
pool=pd.read_parquet(A/'acquisition_uid_ledger.parquet');pool['legacy_pair_id']=pool.pair_id;pool['pair_id']=pool.pair_id.map(mp);pool['source_kind']='existing_normalized';pool=pool[['pair_id','cell_uid','source_row','legacy_pair_id','source_kind']]
held=pd.read_parquet(A/'source/heldout_uids.parquet');held['pair_id']=held.pair_id.map(mp)
split=pd.read_parquet(P/'split_manifest.parquet');train=split[split.split=='pilot_training'][['pair_id','cell_uid']].copy();train['pair_id']=train.pair_id.map(mp);assert len(train)==153338
new=q[q.eligible&q.legacy_pair_id.isna()].copy();print('Expanded panel',len(lines),len(drugs),'new eligible pairs',len(new),flush=True)
if not (R/'new_candidate_cells.parquet').exists():
 data=ds.dataset('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M/metadata/obs_metadata.parquet',format='parquet')
 cells=data.to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID'],filter=(ds.field('plate')=='plate6')&(ds.field('pass_filter')=='full')&ds.field('cell_name').isin(lines)&ds.field('sample').isin(new['sample'].unique().tolist())).to_pandas()
 for k in cells:cells[k]=cells[k].astype(str)
 cells=cells.merge(new[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one');cells['cell_uid']=cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].agg('|'.join,axis=1);assert cells.cell_uid.is_unique
 prior=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_panelB_20x80_seed0_20261117/source/new_heldout_uids.parquet');priorids=set(pd.read_parquet(prior).cell_uid) if prior.exists() else set()
 candidates=[];tests=[];dev=[]
 for j,v in cells.groupby('pair_id',sort=True):
  expected=int(q.set_index('pair_id').loc[j,'n_cells']);assert len(v)==expected,(j,len(v),expected)
  v=v.sort_values('cell_uid').reset_index(drop=True);v=v.iloc[np.random.default_rng(np.random.SeedSequence([seed,int(j)])).permutation(len(v))];protected=v[v.cell_uid.isin(priorids)];assert len(protected) in [0,250]
  rest=v[~v.cell_uid.isin(priorids)];test=pd.concat([protected,rest.iloc[:250-len(protected)]],ignore_index=True);rest=rest.iloc[250-len(protected):];tests.append(test[['pair_id','cell_uid']]);dev.append(rest.iloc[:250][['pair_id','cell_uid']]);candidates.append(rest.iloc[250:]);assert len(rest)>=500
 nc=pd.concat(candidates,ignore_index=True);nh=pd.concat(tests,ignore_index=True);nd=pd.concat(dev,ignore_index=True);nc.to_parquet(R/'new_candidate_cells.parquet',index=False);nh.to_parquet(R/'new_holdout_uids.parquet',index=False);nd.to_parquet(R/'new_development_uids.parquet',index=False)
 print('New metadata splits fixed',len(nc),len(nh),len(nd),flush=True)
else:
 nc=pd.read_parquet(R/'new_candidate_cells.parquet');nh=pd.read_parquet(R/'new_holdout_uids.parquet');nd=pd.read_parquet(R/'new_development_uids.parquet')
nc2=nc[['pair_id','cell_uid']].copy();nc2['source_row']=-1;nc2['legacy_pair_id']=-1;nc2['source_kind']='raw_metadata_extraction_pending';pool=pd.concat([pool,nc2],ignore_index=True);held=pd.concat([held[['pair_id','cell_uid']],nh],ignore_index=True)
assert pool.cell_uid.is_unique and held.cell_uid.is_unique and not pool.cell_uid.isin(held.cell_uid).any() and not pool.cell_uid.isin(train.cell_uid).any() and not pool.cell_uid.isin(nd.cell_uid).any();assert not nd.cell_uid.isin(held.cell_uid).any();assert not train.cell_uid.isin(held.cell_uid).any()
pool=pool.sort_values(['pair_id','cell_uid']).reset_index(drop=True);pool['within_pair_uid_order']=pool.groupby('pair_id').cumcount();pool.to_parquet(R/'candidate_uid_ledger.parquet',index=False);held.to_parquet(R/'holdout_uids.parquet',index=False);train.to_parquet(R/'pilot_uid_ledger.parquet',index=False)
q['candidate_cells']=q.pair_id.map(pool.groupby('pair_id').size()).fillna(0).astype(int);q['pilot_cells']=q.pair_id.map(train.groupby('pair_id').size()).fillna(0).astype(int);q['eligible']=q.candidate_cells>=250;q['pilot_pair']=q.pilot_cells>0;assert q[q.family=='oldxold'].pilot_pair.all();q.to_csv(H/'conditions.csv',index=False)
ctrl[['cell_name','cell_line','n_cells','group_id']].to_csv(H/'control_inventory.csv',index=False)
cap=q.set_index('pair_id').candidate_cells.to_numpy();caps=cap//20;eligible=q.loc[q.eligible,'pair_id'].to_numpy();family={f:q.loc[q.eligible&(q.family==f),'pair_id'].to_numpy() for f in ['oldxold','newxold','oldxnew','newxnew']};used=np.zeros(len(q),int);alloc=[];summ=[];template_count=0;rejections=0
# Base1000 allocations are integer counts; scale by1,2,5,10,20 for EXACT matched proportions.
def apportion(ids,total,style):
 c=caps[ids];assert c.sum()>=total and (c>=1).all();w=np.ones(len(ids)) if style=='balanced' else rng.lognormal(0,1,len(ids));lo=0.;hi=total/max(w.min(),1e-12)
 for _ in range(80):
  mid=(lo+hi)/2
  if np.clip(mid*w,1,c).sum()<total:lo=mid
  else:hi=mid
 z=np.clip(hi*w,1,c);v=np.floor(z).astype(int);n=total-v.sum();order=np.argsort(-(z-v),kind='stable')
 for k in order:
  if n<=0:break
  if v[k]<c[k]:v[k]+=1;n-=1
 assert n==0 and v.sum()==total and np.all((v>=1)&(v<=c));return v

def choose(pop,n,need,forced=None):
 global rejections
 for attempt in range(100):
  pp=pop if forced is None else pop[pop!=forced];w=1/(1+used[pp]);ids=rng.choice(pp,n-(forced is not None),replace=False,p=w/w.sum());ids=ids if forced is None else np.r_[forced,ids]
  if caps[ids].sum()>=need:return ids
  rejections+=1
 # Deterministic capacity repair after rejection: retain forced coverage pair.
 for incoming in pop[np.argsort(-caps[pop],kind='stable')]:
  if incoming in ids:continue
  removable=np.array([k for k,j in enumerate(ids) if j!=forced]);k=removable[np.argmin(caps[ids[removable]])]
  if caps[incoming]>caps[ids[k]]:ids[k]=incoming
  if caps[ids].sum()>=need:return ids
 raise RuntimeError('No feasible family/breadth combination')

def make(f,n,style,rep,forced=None):
 global template_count
 if f=='mixed':
  parts=[choose(family[k],n//4,250) for k in family];ids=np.concatenate(parts);v=np.concatenate([apportion(x,250,style) for x in parts])
 else:
  ids=choose(eligible if f=='random' else family[f],n,1000,forced);v=apportion(ids,1000,style)
 used[ids]+=1;tid=f'T{template_count:04d}';template_count+=1
 for size in [1000,2000,3000,4000,5000]:
  bid=f'{tid}_N{size:05d}';counts=v*(size//1000);assert counts.sum()==size and np.all(counts<=cap[ids]);seen=q.set_index('pair_id').loc[ids];famcells={k:int(counts[seen.family.to_numpy()==k].sum()) for k in family}
  summ.append(dict(batch_id=bid,template_id=tid,family=f,allocation=style,pairs=n,total_cells=size,replicate=rep,coverage_supplement=forced is not None,lines=seen.cell_name.nunique(),drugs=seen.drug.nunique(),min_cells=int(counts.min()),max_cells=int(counts.max()),**famcells))
  alloc.extend(dict(batch_id=bid,template_id=tid,pair_id=int(j),cells=int(c)) for j,c in zip(ids,counts))
for f in [*family,'mixed','random']:
 for n in [16,64]:
  for style in ['balanced','uneven']:
   for rep in range(40):make(f,n,style,rep)
missing=eligible[used[eligible]==0]
for j in missing:
 if used[j]==0:make('random',64,'uneven',-1,int(j))
a=pd.DataFrame(alloc);s=pd.DataFrame(summ);assert (used[eligible]>0).all();assert not a.duplicated(['batch_id','pair_id']).any();assert np.array_equal(a.groupby('batch_id').cells.sum().sort_index(),s.set_index('batch_id').total_cells.sort_index());assert np.all(a.cells<=a.pair_id.map(dict(enumerate(cap))))
a.to_csv(H/'batch_allocations.csv',index=False);s.to_csv(H/'batch_catalog.csv',index=False)
coverage=q[['pair_id','cell_name','drug','family','eligible','candidate_cells','pilot_cells']].copy();coverage['templates_including_pair']=used;coverage.to_csv(H/'pair_coverage.csv',index=False)
results=H/'results';results.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10})
fig,axes=plt.subplots(1,2,figsize=(16,7),gridspec_kw={'width_ratios':[1.5,1]});grid=q.pivot(index='cell_name',columns='drug',values='candidate_cells').reindex(index=lines,columns=drugs).to_numpy();im=axes[0].imshow(np.ma.masked_where(grid==0,np.log10(np.maximum(grid,1))),aspect='auto',cmap='viridis');axes[0].axhline(3.5,color='white',lw=1.3);axes[0].axvline(35.5,color='white',lw=1.3);axes[0].set_yticks(range(len(lines)),lines,fontsize=7);axes[0].set_xlabel('94 drugs: first36 are pilot drugs');axes[0].set_title('Candidate cells per pair | 44 lines ×94 drugs');fig.colorbar(im,ax=axes[0],label='log10(candidate cells)',fraction=.025)
tab=s.groupby(['family','total_cells']).size().unstack().reindex([*family,'mixed','random']);im2=axes[1].imshow(tab,aspect='auto',cmap='Blues',vmin=0);axes[1].set_xticks(range(5),['1k','2k','3k','4k','5k']);axes[1].set_yticks(range(6),tab.index);axes[1].set_xlabel('Total cells per bundle');axes[1].set_title('Number of candidate bundles')
for i in range(6):
 for j in range(5):axes[1].text(j,i,str(int(tab.iloc[i,j])),ha='center',va='center',color='white')
fig.suptitle('Pilot-only start: 153,338 cells,4 lines ×36 drugs | batch design only');fig.tight_layout();fig.savefig(results/'panel_and_menu.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(15,7),sharey=True)
for ax,f in zip(axes.flat,[*family,'mixed','random']):
 tid=s[(s.family==f)&(s.pairs==16)&(s.allocation=='uneven')].template_id.iloc[0];v=a[a.batch_id==tid+'_N05000'].sort_values('cells',ascending=False);ax.bar(range(len(v)),v.cells,color='#427a91');ax.set_title(f+' |5k cells,16 pairs');ax.set_xlabel('Experiment within bundle');ax.set_ylabel('Cells')
fig.suptitle('Example uneven bundles | identical supports also offered at1k,2k,3k,4k');fig.tight_layout();fig.savefig(results/'example_batches.png',dpi=180);plt.close(fig)
receipt=dict(status='BATCH_MENU_GENERATED_NOT_TRAINING_READY',seed=seed,pilot_cells=len(train),pilot_lines=len(pl),pilot_drugs=len(pdg),pilot_checkpoint_sha256=checkpoint_hashes,lines=len(lines),drugs=len(drugs),possible_pairs=len(q),eligible_pairs=len(eligible),candidate_cells=len(pool),evaluation_cells=len(held),new_development_cells=len(nd),new_pairs=len(new),prior_panel_retained=True,family_pairs={k:len(v) for k,v in family.items()},batch_count=len(s),templates=template_count,matched_sizes=[1000,2000,3000,4000,5000],breadths=[16,64],base_templates=960,coverage_supplement_templates=template_count-960,all_eligible_pairs_represented=True,capacity_rejections=rejections,actual_cell_extraction_pending_for_new_pairs=True,holdout_expression_read=False,model_training_launched=False,acquisition_launched=False,disjoint_pilot_candidates_holdout=True,existing_split_reused=True,oldxold_unseen_pairs=0,outputs_sha256={n:sha(H/n) for n in ['conditions.csv','batch_catalog.csv','batch_allocations.csv','pair_coverage.csv']},ledger_sha256=sha(R/'candidate_uid_ledger.parquet'),holdout_sha256=sha(R/'holdout_uids.parquet'),source_code_sha256=sha(Path(__file__)),time=time.time());save(H/'GENERATION_RECEIPT.json',receipt);print(json.dumps(receipt,indent=2),flush=True)
