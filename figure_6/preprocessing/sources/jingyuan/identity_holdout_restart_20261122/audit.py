from pathlib import Path
import json, hashlib, os, sys
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.dataset as ds
H=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/identity_holdout_restart_20261122'); B=H.parent
S=Path('/n/netscratch/rongma_lab/Lab/jingyuan'); R=S/H.name; D=S/'structured_batches_pilot_20261120'; P=S/'pilot_half_prnet_state_20261117'
pa.set_cpu_count(4);pa.set_io_thread_count(4)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''): h.update(b)
 return h.hexdigest()
def save(name,obj): (H/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def ranked(values,tag): return sorted(values,key=lambda v:hashlib.sha256(f'20261122|identity-restart-v1|{tag}|{v}'.encode()).hexdigest())
q=pd.read_csv(B/'structured_batches_pilot_20261120/conditions.csv').sort_values('pair_id')
old=pd.read_csv('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1/conditions.csv')
pl=set(q.loc[q.pilot_cells>0,'cell_name']); pdg=set(q.loc[q.pilot_cells>0,'drug']); control_exposed=set(old.cell_name)
assert len(control_exposed)==20 and pl<=control_exposed
# Group salt/hydrate aliases by standardized parent chemistry before declaring drugs unseen.
sys.path.insert(0,str(B/'tahoe_full_panel_20drug_10line_20261026/bank/pythonlibs'))
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
chem=pd.read_csv(B/'tahoe_full_panel_20drug_10line_20261026/drugs.csv')
lookup={str(r.drug).strip().casefold():r.canonical_smiles for r in chem.itertuples()}
def parent(name):
 mol=Chem.MolFromSmiles(lookup[name.strip().casefold()]);assert mol is not None
 mol=rdMolStandardize.FragmentParent(mol)
 mol=rdMolStandardize.Uncharger().uncharge(mol)
 mol=rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
 return Chem.MolToSmiles(mol,isomericSmiles=True)
parent_map={d:parent(d) for d in sorted(q.drug.unique())};pilot_parents={parent_map[d] for d in pdg}
hl=ranked(set(q.cell_name)-control_exposed,'heldout-line')[:10];hd=[];heldout_parents=set()
for d in ranked(set(q.drug)-pdg,'heldout-drug'):
 if parent_map[d] not in pilot_parents|heldout_parents:
  hd.append(d);heldout_parents.add(parent_map[d])
 if len(hd)==10:break
excluded_drugs=sorted(d for d,p in parent_map.items() if p in heldout_parents)
pd.DataFrame([dict(drug=d,parent_smiles=p,heldout_parent=p in heldout_parents,pilot_parent=p in pilot_parents) for d,p in parent_map.items()]).to_csv(H/'drug_identity_aliases.csv',index=False)
assert len(hl)==len(hd)==10
q['heldout_line']=q.cell_name.isin(hl);q['heldout_drug']=q.drug.isin(excluded_drugs)
q['identity_training_allowed']=~(q.heldout_line|q.heldout_drug)
q['acquisition_allowed']=q.identity_training_allowed&q.eligible
q['allowed_candidate_cells']=q.candidate_cells.where(q.acquisition_allowed,0)
pilot=pd.read_parquet(D/'pilot_uid_ledger.parquet');pool=pd.read_parquet(D/'candidate_uid_ledger.parquet');held=pd.read_parquet(D/'holdout_uids.parquet')
assert pilot.cell_uid.is_unique and pool.cell_uid.is_unique and held.cell_uid.is_unique
assert not pilot.cell_uid.isin(pool.cell_uid).any() and not pilot.cell_uid.isin(held.cell_uid).any() and not pool.cell_uid.isin(held.cell_uid).any()
assert set(pilot.pair_id)<=set(q.loc[q.identity_training_allowed,'pair_id'])
pool=pool[pool.pair_id.isin(q.loc[q.acquisition_allowed,'pair_id'])].copy()
assert len(pool)==int(q.allowed_candidate_cells.sum()) and len(pool)>=500000
pool.to_parquet(R/'candidate_uid_ledger.parquet',index=False);pilot.to_parquet(R/'pilot_uid_ledger.parquet',index=False)
print('IDENTITY SPLIT',hl,hd,'CAPACITY',len(pool),flush=True)
# Independent metadata recount, including every low-count pair. No expression/model results read.
meta=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M/metadata/obs_metadata.parquet')
filt=(ds.field('plate')=='plate6')&(ds.field('pass_filter')=='full')&ds.field('cell_name').isin(sorted(q.cell_name.unique()))&ds.field('sample').isin(sorted(q['sample'].unique()))
tab=ds.dataset(meta,format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID'],filter=filt)
cells=tab.to_pandas();del tab
for k in cells: cells[k]=cells[k].astype(str)
cells=cells.merge(q[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one')
cells['cell_uid']=['|'.join(x) for x in cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].itertuples(index=False,name=None)]
assert cells.cell_uid.is_unique
counts=cells.groupby('pair_id').size();assert counts.reindex(q.pair_id,fill_value=0).to_numpy().tolist()==q.n_cells.tolist()
assert pilot.cell_uid.isin(cells.cell_uid).all() and pool.cell_uid.isin(cells.cell_uid).all() and held.cell_uid.isin(cells.cell_uid).all()
print('RAW METADATA COUNTS VERIFIED',len(cells),flush=True)
# Preserve existing fixed test UIDs. Extend references to pairs omitted previously using up to250 real cells.
existing=set(held.pair_id); extra=[]
for j,g in cells[~cells.pair_id.isin(existing)].groupby('pair_id',sort=True):
 g=g.sort_values('cell_uid'); ix=np.random.default_rng(np.random.SeedSequence([20261122,int(j),741])).permutation(len(g))[:250]
 extra.append(g.iloc[ix][['pair_id','cell_uid']])
evalcells=pd.concat([held[['pair_id','cell_uid']],*extra],ignore_index=True)
assert evalcells.cell_uid.is_unique and not evalcells.cell_uid.isin(pool.cell_uid).any() and not evalcells.cell_uid.isin(pilot.cell_uid).any()
evalcells.to_parquet(R/'evaluation_uid_ledger.parquet',index=False)
q['evaluation_cells']=q.pair_id.map(evalcells.groupby('pair_id').size()).fillna(0).astype(int)
assert (q.evaluation_cells>0).all()
q.to_csv(H/'split_pairs.csv',index=False)
# Common fixed panel: random allowed identities, independent of errors; ensure treated exposure by a counted common prefix.
sl=ranked(set(q.cell_name)-set(hl),'panel-seen-line')[:10]; sd=ranked(set(q.drug)-set(excluded_drugs),'panel-seen-drug')[:10]
# Acquire one250-cell eligible pair for each selected identity not in treated pilot; deterministic SHA order, no response access.
covered_l=set(pl);covered_d=set(pdg);prefix=[];remaining=q.set_index('pair_id').allowed_candidate_cells.to_dict()
for typ,values in [('cell_name',sl),('drug',sd)]:
 for value in values:
  if value in (covered_l if typ=='cell_name' else covered_d):continue
  opts=q[q.acquisition_allowed&(q[typ]==value)&(q.pair_id.map(remaining)>=250)]
  assert len(opts), (typ,value)
  j=ranked(opts.pair_id.tolist(),f'coverage-{typ}-{value}')[0]; row=q.set_index('pair_id').loc[j]
  prefix.append({'pair_id':int(j),'cell_name':row.cell_name,'drug':row.drug,'cells':250});remaining[j]-=250;covered_l.add(row.cell_name);covered_d.add(row.drug)
assert set(sl)<=covered_l and set(sd)<=covered_d
panel=q[q.cell_name.isin(sl+hl)&q.drug.isin(sd+hd)].copy();assert len(panel)==400
panel['line_panel_status']=np.where(panel.heldout_line,'adaptation-unseen','seen-after-common-prefix')
panel['drug_panel_status']=np.where(panel.heldout_drug,'adaptation-unseen','seen-after-common-prefix')
panel.to_csv(H/'heatmap_20x20.csv',index=False)
# Metadata availability is not extraction success: record all shard paths and nonempty file availability.
shards=json.loads((S/'acquisition_structured_pilot_seed0_20261120/source/shards.json').read_text());missing=[p for p in shards if not Path(p).is_file() or Path(p).stat().st_size==0];assert len(shards)==3388 and not missing
checks=json.loads((B/'pilot_half_prnet_state_20261117/CONVERGENCE_VERIFIED.json').read_text())['models'];ck={m:sha(P/m/'convergence/pilot.pt') for m in checks};assert all(ck[m]==checks[m]['sha256'] for m in ck)
manifest=dict(version=1,selection='SHA256 rank of UTF8 20261122|identity-restart-v1|tag|identity; fixed before reading model errors; conditional on pilot exposure',heldout_lines=hl,heldout_drugs=hd,excluded_drug_aliases=excluded_drugs,heldout_parent_smiles=sorted(heldout_parents),allowed_lines=sorted(set(q.cell_name)-set(hl)),allowed_drugs=sorted(set(q.drug)-set(excluded_drugs)),pilot_treated_lines=sorted(pl),pilot_treated_drugs=sorted(pdg),pilot_PRnet_control_lines=sorted(control_exposed),pilot_STATE_control_input_training_lines=sorted(pl),panel_seen_lines=sl,panel_seen_drugs=sd,panel_unseen_lines=hl,panel_unseen_drugs=hd,common_coverage_prefix=prefix,common_prefix_added_cells=sum(x['cells'] for x in prefix),common_prefix_policy='Identical counted250-cell pair blocks for all methods/seeds before policy selection. Ensures10 treated-seen identities each in common fixed panel at100k..500k. Pilot panel uses actual exposure labels, not forced10seen.',budget_cells=500000,models=['PRnet','STATE'],methods=['IMS','Random','BADGE','corrected frozen ITERPERT'],seeds=[0,1,2],evaluation_budgets=[0,100000,200000,300000,400000,500000],candidate_ledger=str(R/'candidate_uid_ledger.parquet'),evaluation_ledger=str(R/'evaluation_uid_ledger.parquet'),pilot_ledger=str(R/'pilot_uid_ledger.parquet'),pilot_checkpoint_sha256=ck,pilot_reuse_status='Identity exclusions pass at treated UID and entire20line control-array level; final provenance/runtime gate required before reuse.',training_status='NOT_LAUNCHED',inference_controls='Heldout-line controls permitted only as frozen evaluation-time query inputs; no gradients, selection, replay, normalization-fit, or stopping decisions. Claim is control-conditioned adaptation generalization.',pretraining_claim='No never-seen claim. Frozen STATE SE pretraining and1977gene panel/frozen policy calibration have upstream exposure needing provenance disclosure.',hashes={str(p):sha(p) for p in [H/'audit.py',H/'split_pairs.csv',H/'heatmap_20x20.csv',R/'candidate_uid_ledger.parquet',R/'evaluation_uid_ledger.parquet',R/'pilot_uid_ledger.parquet']})
save('SPLIT_MANIFEST.json',manifest)
report=dict(status='DATA_IDENTITY_AUDIT_PASSED_TRAINING_NOT_READY',raw_pairs=len(q),raw_cells=len(cells),lines=q.cell_name.nunique(),drugs=q.drug.nunique(),raw_pairs_below750=int((q.n_cells<750).sum()),excluded_drug_names_including_aliases=len(excluded_drugs),heldout_chemical_parents=len(heldout_parents),allowed_acquisition_pairs=int(q.acquisition_allowed.sum()),allowed_candidate_cells=len(pool),capacity_after500k=len(pool)-500000,excluded_candidate_cells=int(q.candidate_cells.sum())-len(pool),pilot_cells=len(pilot),pilot_checkpoint_hashes_verified=True,heldout_identity_pilot_overlap=0,heldout_identity_candidate_overlap=0,heldout_line_control_array_overlap=0,evaluation_pairs=int((q.evaluation_cells>0).sum()),evaluation_cells=len(evalcells),new_reference_pairs=len(extra),panel_pairs=len(panel),panel_raw_min=int(panel.n_cells.min()),panel_raw_max=int(panel.n_cells.max()),panel_reference_min=int(panel.evaluation_cells.min()),panel_reference_max=int(panel.evaluation_cells.max()),panel_pairs_below750=int((panel.n_cells<750).sum()),common_prefix_cells=manifest['common_prefix_added_cells'],raw_shards_available=len(shards),raw_expression_extraction_verified=False,metadata_counts_independently_verified=True,job=os.environ.get('SLURM_JOB_ID'),remaining_gates=['Extract and validate measured evaluation cells and disjoint query/reference controls','Audit frozen policy calibration and upstream representation provenance','Regenerate candidate-only menu and IMS plan; prove full500k feasible for all selectors','Implement exclusion assertions for controls, replay, gradients, policy features and every budget','Implement and smoke-test permanent checkpoint/per-cell prediction/metric contracts before training'])
save('AUDIT_REPORT.json',report);print(json.dumps(report,indent=2),flush=True)
