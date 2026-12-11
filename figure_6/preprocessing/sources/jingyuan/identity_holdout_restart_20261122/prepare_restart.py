from pathlib import Path
import os,sys,json,shutil,hashlib
import numpy as np,pandas as pd,pyarrow as pa,pyarrow.dataset as ds
from scipy import sparse
H=Path(__file__).resolve().parent;B=H.parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/H.name;S=R/'raw_reference';OLD=R.parent/'acquisition_structured_pilot_seed0_20261120';C=R.parent/'tahoe_STATE_full_150x5_20261028';q=pd.read_csv(H/'split_pairs.csv').sort_values('pair_id');stage=sys.argv[1]
pa.set_cpu_count(4);pa.set_io_thread_count(2)
def save(name,v): (H/name).write_text(json.dumps(v,indent=2)+'\n')
if stage=='metadata':
 S.mkdir(exist_ok=True);(R/'logs').mkdir(exist_ok=True)
 for name in ['genes.csv','shards.json','source_pipeline.py']:shutil.copy2(OLD/'source'/name,S/name)
 (S/'config.json').write_text(json.dumps({'extract_chunks':64}))
 # Derive identities of original750 control cells from the full cache and compare unordered exact expression rows.
 cm=pd.read_parquet(C/'cache/metadata.parquet');u=pd.read_parquet(C/'cache/uids.parquet');assert len(cm)==len(u)
 cm['cell_uid']=u.cell_uid.to_numpy();groups=pd.read_csv(C/'groups.csv');cg=groups[(groups.kind=='control')&(groups.plate=='plate6')&groups.cell_name.isin(q.cell_name)]
 Y=np.load(C/'cache/Y.npy',mmap_mode='r');storage=np.load(C/'cache/storage_index.npy',mmap_mode='r');ctrl=np.load(OLD/'controls_expression.npy',mmap_mode='r');ctrluids=[];matches=[]
 def rowhash(a):return sorted(hashlib.sha256(row.tobytes()).hexdigest() for row in np.asarray(a,dtype=np.float32))
 for row in q.drop_duplicates('line_index').sort_values('line_index').itertuples():
  gid=int(cg[cg.cell_name==row.cell_name].group_id.iloc[0]);v=cm[cm.group_id==gid].sort_values('row');arr=np.asarray(Y[storage[v.row.to_numpy()]])
  match=rowhash(arr)==rowhash(ctrl[row.line_index]);source='full150cache'
  if not match:
   source='matched_stratified_actual_control_uids'
   v=pd.read_parquet(R.parent/'tahoe_STATE_matched_stratified_20261027/actual_cached_control_uids.parquet');v=v[v.cell_name==row.cell_name].sort_values('order');assert len(v)==750
   gid=int(v.group_id.iloc[0]);arr=np.load(R.parent/'tahoe_pilot/expanded_20x20_20261025/normalized'/f'g{gid:03d}.npy',mmap_mode='r')[v.group_cell_index.to_numpy()]
   match=rowhash(arr)==rowhash(ctrl[row.line_index])
  assert v.cell_uid.str.split('|').str[-1].eq(row.cell_line).all()
  matches.append({'line':row.cell_name,'exact_control_rows_match':match,'cached_cells':len(v),'source':source})
  v=v.copy();v['line_index']=row.line_index;ctrluids.append(v[['line_index','cell_uid']])
 cu=pd.concat(ctrluids,ignore_index=True);cu.to_parquet(R/'original_control_uids.parquet',index=False);save('CONTROL_UID_AUDIT.json',{'lines':matches,'all_exact':all(z['exact_control_rows_match'] for z in matches)})
 assert all(z['exact_control_rows_match'] for z in matches),'Original controls do not match cached provenance'
 low=q[q.n_cells<750];cols=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'];d=ds.dataset('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M/metadata/obs_metadata.parquet')
 # Low-count treated metadata and the raw control sample population; low-count pairs stay evaluation-only.
 names=sorted(set(low['sample'])|set(cg['sample'].dropna()))
 f=(ds.field('plate')=='plate6')&(ds.field('pass_filter')=='full')&ds.field('cell_name').isin(q.cell_name.unique().tolist())
 raw=d.to_table(columns=cols,filter=f).to_pandas()
 for k in cols[:-1]:raw[k]=raw[k].astype(str)
 raw['cell_uid']=['|'.join(x) for x in raw[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].itertuples(index=False,name=None)]
 v=raw.merge(low[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one');v['group_id']=v.pair_id
 assert v.groupby('pair_id').size().reindex(low.pair_id).tolist()==low.n_cells.tolist()
 # Controls sample names are encoded in the cached UIDs; groups can have blank sample labels.
 control_samples=sorted(set(cu.cell_uid.str.split('|').str[1]));controlraw=raw[raw['sample'].isin(control_samples)&~raw.cell_uid.isin(cu.cell_uid)].copy();del raw
 cs=[]
 for row in q.drop_duplicates('line_index').sort_values('line_index').itertuples():
  g=controlraw[controlraw.cell_name==row.cell_name].sort_values('cell_uid');assert len(g)>=2,(row.cell_name,len(g));g=g.iloc[np.random.default_rng(2026112200+row.line_index).permutation(len(g))[:750]].copy();g['group_id']=4136+row.line_index;g['pair_id']=-1;cs.append(g)
 v=pd.concat([v,*cs],ignore_index=True).sort_values(['group_id','cell_uid']).reset_index(drop=True);v['group_cell_index']=v.groupby('group_id').cumcount();assert v.cell_uid.is_unique and not v.cell_uid.isin(cu.cell_uid).any()
 v.to_parquet(S/'cells.parquet',index=False);save('REFERENCE_METADATA_READY.json',{'passed':True,'cells':len(v),'low_count_pairs':len(low),'control_groups':len(cs),'minimum_new_controls':min(map(len,cs)),'chunks':64,'existing_reference_source':str(R.parent/'panel_g_deg_replay_20261122/heldout_250.npy')});print('METADATA READY',len(v),flush=True)
elif stage=='extract':
 ns={};exec((S/'source_pipeline.py').read_text().split('p=argparse.ArgumentParser')[0],ns);ns['W']=S;ns['extract'](int(os.environ['SLURM_ARRAY_TASK_ID']))
elif stage=='assemble':
 xs=[];ms=[]
 for i in range(64):
  done=json.loads((S/'extracted'/f'chunk_{i:02d}.json').read_text())
  if done['cells']:xs.append(sparse.load_npz(S/'extracted'/f'chunk_{i:02d}_counts.npz'));ms.append(pd.read_parquet(S/'extracted'/f'chunk_{i:02d}_cells.parquet'))
 x=sparse.vstack(xs,format='csr');del xs;meta=pd.concat(ms,ignore_index=True);del ms;expected=pd.read_parquet(S/'cells.parquet');assert meta.cell_uid.is_unique and set(meta.cell_uid)==set(expected.cell_uid)
 held=pd.read_parquet(H/'ledgers/evaluation_uid_ledger.parquet');hg={int(j):set(g.cell_uid) for j,g in held.groupby('pair_id')}
 out=R/'references';out.mkdir(exist_ok=True);mean=np.empty((4136,1977));var=np.empty_like(mean);n=np.empty(4136,int);rates=[]
 old=np.load(R.parent/'panel_g_deg_replay_20261122/heldout_250.npy',mmap_mode='r');oldq=pd.read_csv(B/'panel_g_deg_replay_20261122/seed_0/conditions.csv');oldids=oldq.loc[oldq.eligible,'pair_id'].to_numpy();assert len(oldids)==len(old)
 for k,j in enumerate(oldids):
  a=np.asarray(old[k]);mean[j]=a.mean(0,dtype=np.float64);var[j]=a.var(0,ddof=1,dtype=np.float64);n[j]=len(a)
 for j,g in meta.groupby('group_id',sort=True):
  ix=g.sort_values('group_cell_index').index.to_numpy();rate=min(1.,1000/float(np.median(meta.loc[ix,'full_umi'])));a=np.random.default_rng(202611200000+int(j)).binomial(x[ix].toarray().astype(np.int64),rate);a=np.log1p(a/np.maximum(a.sum(1),1)[:,None]*10000).astype(np.float32)
  if j<4136:
   take=meta.loc[ix,'cell_uid'].isin(hg[int(j)]).to_numpy();a=a[take];assert len(a)==len(hg[int(j)]);mean[j]=a.mean(0,dtype=np.float64);var[j]=a.var(0,ddof=1,dtype=np.float64);n[j]=len(a)
  np.save(out/f'g{int(j):04d}.npy',a);rates.append({'group_id':int(j),'thinning_rate':rate,'cells':len(a)})
 np.savez_compressed(R/'truth_stats.npz',mean=mean,var=var,n=n);pd.DataFrame(rates).to_csv(H/'REFERENCE_THINNING.csv',index=False)
 control=[np.load(out/f'g{4136+i:04d}.npy') for i in range(44)];np.savez_compressed(R/'reference_control_stats.npz',mean=np.stack([a.mean(0,dtype=np.float64) for a in control]),var=np.stack([a.var(0,ddof=1,dtype=np.float64) for a in control]),n=np.array([len(a) for a in control]))
 assert np.isfinite(mean).all() and np.isfinite(var).all() and (n>=2).all();save('REFERENCES_READY.json',{'passed':True,'pairs':4136,'real_measured_only':True,'min_cells':int(n.min()),'new_control_reference_disjoint_from_training':True});print('REFERENCES READY',flush=True)
