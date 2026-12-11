from pathlib import Path
import ast,json,hashlib,sys
import numpy as np,pandas as pd,pyarrow.dataset as ds
W=Path(__file__).resolve().parent;B=W/'bank';B.mkdir(exist_ok=True)
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');D=ROOT/'data/Tahoe-100M'
SEED=2026102601
def write(name,obj): (W/name).write_text(json.dumps(obj,indent=2))
def prepare():
 if (W/'PREPARED.json').exists():print('already prepared');return
 samples=pd.read_parquet(D/'metadata/sample_metadata.parquet')
 parsed=[]
 for raw in samples.drugname_drugconc:
  a=ast.literal_eval(raw);parsed.append(dict(n_agents=len(a),agent=str(a[0][0]).strip(),dose=float(a[0][1]),unit=str(a[0][2])))
 samples=pd.concat([samples,pd.DataFrame(parsed)],axis=1)
 samples.to_csv(W/'samples.csv',index=False)
 drugs=pd.read_parquet(D/'metadata/drug_metadata.parquet');drugs.to_csv(W/'drugs.csv',index=False)
 lines=pd.read_parquet(D/'metadata/cell_line_metadata.parquet')[['cell_name','Cell_ID_Cellosaur','Organ']].drop_duplicates()
 assert not lines.cell_name.duplicated().any();lines.to_csv(W/'cell_lines.csv',index=False)
 columns=['plate','sample','cell_name','cell_line','tscp_count']
 filt=ds.field('pass_filter')=='full'
 countsfile=W/'all_condition_counts.csv'
 if not countsfile.exists():
  parts=[]
  for i,batch in enumerate(ds.dataset(D/'metadata/obs_metadata.parquet').scanner(columns=columns,filter=filt,batch_size=500000).to_batches()):
   f=batch.to_pandas();f['cell_name']=f.cell_name.astype(str);f['cell_line']=f.cell_line.astype(str)
   parts.append(f.groupby(columns[:4],observed=True).agg(n_cells=('tscp_count','size')).reset_index())
   if i%20==0:print('metadata batch',i,flush=True)
  c=pd.concat(parts).groupby(columns[:4],observed=True).n_cells.sum().reset_index()
  c=c.merge(samples[['sample','plate','drug','agent','dose','unit','n_agents']],on=['sample','plate'],validate='many_to_one')
  c.to_csv(countsfile,index=False)
 c=pd.read_csv(countsfile)
 # Dose is held fixed, not optimized or pooled. plate14 is reserved for future replication.
 ctrl=c[c.drug.eq('DMSO_TF')&c.plate.ne('plate14')].groupby(['plate','cell_name','cell_line'],as_index=False).n_cells.sum()
 ctrl=ctrl[ctrl.n_cells>=750].copy();ctrl['kind']='control';ctrl['drug']='DMSO_TF'
 tr=c[c.n_agents.eq(1)&c.dose.eq(5)&c.unit.eq('uM')&c.drug.ne('DMSO_TF')&c.plate.ne('plate14')&c.n_cells.ge(1000)].copy()
 tr=tr.merge(ctrl[['plate','cell_name','cell_line']],validate='many_to_one')
 # A biological condition has one source plate; metadata-only highest-count choice resolves duplicates.
 tr=tr.sort_values(['n_cells','plate'],ascending=[False,True]).drop_duplicates(['cell_name','drug'])
 # Reuse the earlier metadata-selected 20-drug plate6 panel; expand pilot to ten diverse lines.
 panel=json.loads((ROOT/'jingyuan/tahoe_pilot_20261022/expanded_20x20_20261025/PANEL.json').read_text())
 pilotdrugs=sorted(panel['drugs']);p6=tr[tr.plate.eq('plate6')&tr.drug.isin(pilotdrugs)]
 coverage=p6.groupby('cell_name').agg(drugs=('drug','nunique'),minimum=('n_cells','min')).query('drugs==20').reset_index()
 coverage=coverage.merge(lines,on='cell_name',validate='one_to_one').sort_values(['minimum','cell_name'],ascending=[False,True])
 chosen=[];organs=set()
 for r in coverage.itertuples():
  if r.Organ not in organs:chosen.append(r.cell_name);organs.add(r.Organ)
  if len(chosen)==10:break
 for name in coverage.cell_name:
  if len(chosen)==10:break
  if name not in chosen:chosen.append(name)
 assert len(chosen)==10
 tr=tr.sort_values(['cell_name','drug']).reset_index(drop=True);tr['kind']='treated';tr['pilot']=tr.cell_name.isin(chosen)&tr.drug.isin(pilotdrugs)&tr.plate.eq('plate6')
 assert tr.pilot.sum()==200
 rng=np.random.default_rng(SEED)
 otherlines=sorted(set(tr.cell_name)-set(chosen));otherdrugs=sorted(set(tr.drug)-set(pilotdrugs))
 rng.shuffle(otherlines);rng.shuffle(otherdrugs)
 testlines=otherlines[:4];vallines=otherlines[4:6]
 nd=max(1,round(.1*tr.drug.nunique()));nv=max(1,round(.05*tr.drug.nunique()))
 testdrugs=otherdrugs[:nd];valdrugs=otherdrugs[nd:nd+nv]
 tr['role']='acquisition'
 tr.loc[tr.cell_name.isin(vallines)|tr.drug.isin(valdrugs),'role']='validation'
 tl=tr.cell_name.isin(testlines);td=tr.drug.isin(testdrugs)
 tr.loc[tl&~td,'role']='test_new_line';tr.loc[td&~tl,'role']='test_unseen_drug';tr.loc[td&tl,'role']='joint_ood_unused'
 # Tests do not mix test identities with validation identities.
 tr.loc[(tl|td)&(tr.cell_name.isin(vallines)|tr.drug.isin(valdrugs)),'role']='joint_ood_unused'
 eligible=tr.index[(tr.role=='acquisition')&~tr.pilot].to_numpy();rng.shuffle(eligible)
 ntest=round(.1*len(eligible));tr.loc[eligible[:ntest],'role']='test_unseen_combination'
 tr.loc[eligible[ntest:ntest+round(.05*len(eligible))],'role']='validation'
 tr.loc[tr.pilot,'role']='pilot'
 assert not tr.loc[tr.pilot,'cell_name'].isin(testlines+vallines).any()
 assert not tr.loc[tr.pilot,'drug'].isin(testdrugs+valdrugs).any()
 tr['n_select']=1000
 ctrl=ctrl.merge(tr[['plate','cell_name','cell_line']].drop_duplicates(),validate='one_to_one')
 ctrl['pilot']=False;ctrl['role']='control';ctrl['n_select']=750
 groups=pd.concat([ctrl,tr],ignore_index=True).sort_values(['kind','plate','cell_name','drug']).reset_index(drop=True)
 groups['group_id']=np.arange(len(groups));groups.to_csv(W/'groups.csv',index=False)
 pilot=groups[groups.pilot.fillna(False)];pilot.to_csv(W/'pilot.csv',index=False)
 write('PANEL.json',dict(pilot_drugs=pilotdrugs,pilot_lines=chosen,pilot_conditions=200,test_lines=testlines,validation_lines=vallines,test_drugs=testdrugs,validation_drugs=valdrugs,role_counts=tr.role.value_counts().to_dict(),eligible_drugs=int(tr.drug.nunique()),eligible_lines=int(tr.cell_name.nunique()),eligible_conditions=len(tr),selection_uses_treated_expression=False,dose_uM=5,excluded_plate='plate14',minimum_treated_cells=1000,minimum_controls=750))
 # Pool control wells but retain plate-specific matched controls.
 lookup=c[['plate','sample','cell_name','cell_line','drug']].merge(groups[['plate','cell_name','cell_line','drug','group_id','n_select']],validate='many_to_one')
 lookup=lookup.drop_duplicates(['plate','sample','cell_name','cell_line'])
 lookup.to_csv(W/'sample_lookup.csv',index=False)
 parts=[]
 cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count']
 filter2=(ds.field('pass_filter')=='full')&ds.field('sample').isin(lookup['sample'].unique().tolist())&ds.field('plate').isin(groups.plate.unique().tolist())
 # Priority sampling by stable 64-bit cell UID hash: exact bottom-k across streaming batches.
 for i,batch in enumerate(ds.dataset(D/'metadata/obs_metadata.parquet').scanner(columns=cols,filter=filter2,batch_size=500000).to_batches()):
  f=batch.to_pandas();f['cell_name']=f.cell_name.astype(str);f['cell_line']=f.cell_line.astype(str)
  f=f.merge(lookup[['plate','sample','cell_name','cell_line','group_id','n_select']],validate='many_to_one')
  if not len(f):continue
  hcols=f[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].astype(str)
  f['cell_hash']=pd.util.hash_pandas_object(hcols,index=False).to_numpy(dtype=np.uint64)
  f=f[['group_id','n_select','cell_hash','tscp_count']]
  f=f.sort_values('cell_hash');f=f[f.groupby('group_id').cumcount()<f.n_select]
  parts.append(f)
  if len(parts)>=8:
   z=pd.concat(parts).sort_values('cell_hash');z=z[z.groupby('group_id').cumcount()<z.n_select];parts=[z]
  if i%20==0:print('sampling batch',i,'retained',sum(len(z) for z in parts),flush=True)
 cells=pd.concat(parts).sort_values(['group_id','cell_hash']);cells=cells[cells.groupby('group_id').cumcount()<cells.n_select].copy()
 cells['group_cell_index']=cells.groupby('group_id').cumcount()
 assert cells.cell_hash.is_unique,'hash collision or duplicate source UID'
 actual=cells.groupby('group_id').size();assert np.array_equal(actual.reindex(groups.group_id).to_numpy(),groups.n_select.to_numpy())
 cells.to_parquet(B/'selected_cells.parquet',index=False)
 med=cells.groupby('group_id').tscp_count.median();groups['rho']=np.minimum(1,1000/med.reindex(groups.group_id).to_numpy());groups.to_csv(W/'groups.csv',index=False)
 genes=pd.read_csv(ROOT/'jingyuan/tahoe_pilot_20261022/pilot_covariance_1977/genes.csv');genes.to_csv(W/'genes.csv',index=False)
 write('shards.json',sorted(str(p) for p in (D/'data').glob('train-*.parquet')))
 write('PREPARED.json',dict(selected_cells=len(cells),groups=len(groups),pilot_cells=50000,metadata_only=True,manifest_sha256=hashlib.sha256((B/'selected_cells.parquet').read_bytes()).hexdigest()))
 print((W/'PANEL.json').read_text(),flush=True);print((W/'PREPARED.json').read_text(),flush=True)
if __name__=='__main__':prepare()
