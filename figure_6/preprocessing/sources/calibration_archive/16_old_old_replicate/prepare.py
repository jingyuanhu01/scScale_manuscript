from pathlib import Path
import os,json,sys
import numpy as np,pandas as pd,pyarrow.dataset as ds
from scipy import sparse
H=Path(__file__).resolve().parent;ROOT=H.parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112/old_old_replicate');R.mkdir(exist_ok=True);S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1');DATA=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
mode=sys.argv[1]
if mode=='design':
 p=pd.read_csv(ROOT/'01_pilot_inventory/results/pilot_counts_per_combination.csv');samples=pd.read_parquet(DATA/'metadata/sample_metadata.parquet');base=samples[samples.plate.eq('plate6')&samples.drug.isin(p.drug)];rep=samples[samples.plate.eq('plate14')&samples.drugname_drugconc.isin(base.drugname_drugconc)]
 filt=(ds.field('plate')=='plate14')&ds.field('sample').isin(rep['sample'].tolist())&ds.field('cell_line').isin(p.cell_line_id.unique().tolist())&(ds.field('pass_filter')=='full')
 m=ds.dataset(DATA/'metadata/obs_metadata.parquet').to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line'],filter=filt).to_pandas();m=m.merge(rep[['sample','drug']],on='sample',validate='many_to_one').merge(p[['pair_id','cell_line_id','drug']],left_on=['cell_line','drug'],right_on=['cell_line_id','drug'],validate='many_to_one');m['cell_uid']=m.plate+'|'+m['sample']+'|'+m.BARCODE_SUB_LIB_ID+'|'+m.cell_line.astype(str);assert m.cell_uid.is_unique
 excluded=set(pd.read_parquet(S/'cells.parquet',columns=['cell_uid']).cell_uid)|set(pd.read_parquet(S/'heldout_uids.parquet').cell_uid);assert not set(m.cell_uid)&excluded;m.to_parquet(R/'metadata.parquet',index=False)
 counts=m.groupby('pair_id').size();burn=pd.read_csv(ROOT/'02_simulation_design/design/burnin_combinations.csv');rows=[]
 for bid,b in burn.groupby('burn_id'):
  eligible=[int(j) for j in b.pair_id if counts.get(j,0)>=840];assert len(eligible)>=20,(bid,len(eligible));chosen=np.random.default_rng(20261113000+int(bid[1:])).choice(eligible,20,replace=False)
  for k,j in enumerate(chosen):rows.append(dict(burn_id=bid,trajectory_id=bid+'_OO'+str(k//10+1),pair_id=int(j),cell_order_seed=202611130000+int(bid[1:])*1000+k,available_cells=int(counts[j])))
 pd.DataFrame(rows).to_csv(H/'trajectory_combinations.csv',index=False);counts.to_csv(H/'replicate_counts_full_QC.csv');(H/'DESIGN.json').write_text(json.dumps(dict(trajectories=24,steps=84,cells_per_step=100,total_per_trajectory=8400,combinations_per_trajectory=10,replicate='plate14',QC='full',distinct_combinations_between_two_trajectories=True,evaluation_overlap=0,original_pool_overlap=0,replicate_cells=len(m)),indent=2));print('DESIGN_READY',len(m),flush=True)
elif mode=='extract':
 i=int(os.environ['SLURM_ARRAY_TASK_ID']);m=pd.read_parquet(R/'metadata.parquet');members=pd.read_csv(H/'trajectory_combinations.csv');m=m[m.pair_id.isin(members.pair_id)];lookup=dict(zip(m.cell_uid,m.pair_id));genes=pd.read_csv(S/'genes.csv').token_id.to_numpy();lut={int(t):k for k,t in enumerate(genes)};rows=[];cols=[];values=[];meta=[]
 files=json.loads((S/'shards.json').read_text())[i::16]
 for path in files:
  tab=ds.dataset(path).to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=(ds.field('plate')=='plate14')&ds.field('sample').isin(m['sample'].unique().tolist())&ds.field('cell_line_id').isin(m.cell_line.unique().tolist()))
  for r in tab.to_pylist():
   uid='|'.join([r['plate'],r['sample'],r['BARCODE_SUB_LIB_ID'],r['cell_line_id']])
   if uid not in lookup:continue
   tokens=r['genes'];expr=r['expressions'];idx=len(meta);full=0
   for token,value in zip(tokens,expr):
    if token==1 and value==-2:continue
    assert value>=0 and value==int(value);full+=value
    if token in lut:rows.append(idx);cols.append(lut[token]);values.append(int(value))
   meta.append(dict(cell_uid=uid,pair_id=lookup[uid],full_umi=full))
 x=sparse.csr_matrix((values,(rows,cols)),shape=(len(meta),len(genes)));sparse.save_npz(R/f'chunk_{i}.npz',x);pd.DataFrame(meta,columns=['cell_uid','pair_id','full_umi']).to_parquet(R/f'chunk_{i}.parquet',index=False);print('EXTRACTED',i,len(meta),flush=True)
elif mode=='merge':
 m=pd.concat([pd.read_parquet(R/f'chunk_{i}.parquet') for i in range(16)],ignore_index=True);x=sparse.vstack([sparse.load_npz(R/f'chunk_{i}.npz') for i in range(16)],format='csr');assert m.cell_uid.is_unique
 expected=pd.read_parquet(R/'metadata.parquet');ids=pd.read_csv(H/'trajectory_combinations.csv').pair_id.unique();assert set(m.cell_uid)==set(expected[expected.pair_id.isin(ids)].cell_uid);(R/'cells').mkdir(exist_ok=True);rates=[]
 for j,g in m.groupby('pair_id'):
  ix=g.sort_values('cell_uid').index.to_numpy();rate=min(1.,1000/np.median(m.loc[ix,'full_umi']));a=np.random.default_rng(202611140000+int(j)).binomial(x[ix].toarray().astype(np.int64),rate);a=np.log1p(a/np.maximum(a.sum(1),1)[:,None]*10000).astype(np.float32);assert np.isfinite(a).all();np.save(R/'cells'/f'p{j:03d}.npy',a);m.loc[ix,['cell_uid']].reset_index(drop=True).to_parquet(R/'cells'/f'p{j:03d}.parquet',index=False);rates.append(dict(pair_id=int(j),cells=len(ix),thinning_rate=rate))
 pd.DataFrame(rates).to_csv(H/'NORMALIZATION.csv',index=False);(R/'READY.json').write_text(json.dumps(dict(cells=len(m),arrays=len(ids),normalized=True)));print('CELLS_READY',len(m),flush=True)
