"""Prepare frozen nested 12.8m samples and dispatch data-only source/assembly jobs."""
from pathlib import Path
import importlib.util,hashlib,json,os,subprocess,time
import numpy as np
import pandas as pd
import requests
S=Path('@ROOT@/work/pretraining_cell_scaling')
LAB=Path('@ROOT@/work/pretraining_cell_scaling')
D=S/'scripts/cell_extension_12800k'; M=S/'manifests/cell_extension_12800k'
OLD=S/'manifests/cell_extension_6400k'; O=M/'direct_source'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,value):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2)+'\n');os.replace(t,p)
def parquet(p,df):
 t=p.with_suffix(p.suffix+'.tmp');df.to_parquet(t,index=False);os.replace(t,p)
print('LOAD_ELIGIBLE_METADATA_ONLY',flush=True)
sampler_file=LAB/'scripts/01_build_sampling_manifests.py'
spec=importlib.util.spec_from_file_location('frozen_sampler',sampler_file)
sampler=importlib.util.module_from_spec(spec);spec.loader.exec_module(sampler)
cache=M/'eligible_sctab_obs.parquet'; provenance=M/'eligible_source.json'
if cache.exists() and provenance.exists():
 eligible=pd.read_parquet(cache); source=json.loads(provenance.read_text())
else:
 eligible,source=sampler.eligible_sctab_obs()
 assert len(eligible)==sampler.EXPECTED_ELIGIBLE_CELLS
 parquet(cache,eligible);save(provenance,source)
assert len(eligible)==22190622 and eligible.soma_joinid.is_unique
ids=eligible.soma_joinid.to_numpy(dtype=np.int64)
for seed in range(3):
 oldpath=OLD/f'sctab_seed{seed}_n6400000_cells.parquet'; before=sha(oldpath)
 old=pd.read_parquet(oldpath).sort_values('sampling_rank')
 assert len(old)==6400000 and old.soma_joinid.is_unique and np.array_equal(old.sampling_rank,np.arange(6400000))
 assert np.isin(old.soma_joinid,ids).all()
 remaining=np.flatnonzero(~np.isin(ids,old.soma_joinid.to_numpy()))
 rng_seed=202610170+seed
 positions=np.random.default_rng(rng_seed).choice(remaining,size=6400000,replace=False)
 extra=eligible.iloc[positions].copy();extra.insert(0,'sampling_rank',np.arange(6400000,12800000,dtype=np.int64));extra.insert(0,'seed',seed)
 combined=pd.concat([old,extra],ignore_index=True)
 assert len(combined)==12800000 and combined.soma_joinid.is_unique
 pd.testing.assert_frame_equal(combined.iloc[:6400000].reset_index(drop=True),old.reset_index(drop=True),check_dtype=False,check_categorical=False)
 path=M/f'sctab_seed{seed}_n12800000_cells.parquet'
 if path.exists():
  prior=pd.read_parquet(path);assert np.array_equal(prior.soma_joinid,combined.soma_joinid)
 else:parquet(path,combined)
 assert sha(oldpath)==before
 save(M/f'sampling_seed{seed}.json',dict(source=source,sampling_seed=seed,extension_rng_seed=rng_seed,original_manifest_sha256=before,manifest_sha256=sha(path),original_prefix_cells=6400000,sizes=[12800000],model_seed=20260821,sampler_sha256=sha(sampler_file)))
 print('MANIFEST_VALIDATED',seed,len(combined),flush=True)
del eligible,ids,old,extra,combined
(M/'_MANIFESTS_SUCCESS').write_text('all three nested samples validated\n')
needed=pd.concat([pd.read_parquet(M/f'sctab_seed{s}_n12800000_cells.parquet',columns=['soma_joinid','dataset_id']).iloc[6400000:] for s in range(3)]).drop_duplicates('soma_joinid')
counts=needed.groupby('dataset_id',observed=True).soma_joinid.nunique()
prior=pd.read_csv(OLD/'direct_source/download_inventory.tsv',sep='\t').set_index('dataset_id')
datasets=pd.read_parquet(OLD/'direct_source/datasets.parquet')
new=set(counts.index)-set(datasets.dataset_id)
if new:
 import cellxgene_census
 with cellxgene_census.open_soma(census_version='2023-05-15') as census:
  datasets=census['census_info']['datasets'].read().concat().to_pandas()
datasets=datasets[datasets.dataset_id.isin(counts.index)].copy();datasets['needed_cells']=datasets.dataset_id.map(counts)
assert set(datasets.dataset_id)==set(counts.index)
parquet(O/'datasets.parquet',datasets)
records=[]; missing_bytes=0; cached=0
base='https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2023-05-15/h5ads/'
for row in datasets.itertuples():
 if row.dataset_id in prior.index:
  record=prior.loc[row.dataset_id].to_dict();record['dataset_id']=row.dataset_id
 else:
  url=base+row.dataset_h5ad_path
  response=requests.head(url,timeout=60);response.raise_for_status()
  record=dict(dataset_id=row.dataset_id,url=url,bytes=int(response.headers['Content-Length']),etag=response.headers.get('ETag',''))
 record['needed_cells']=int(counts[row.dataset_id]);record['bytes']=int(record['bytes'])
 path=S/'source_h5ad_2023-05-15'/f'{row.dataset_id}.h5ad'
 if path.exists():
  assert path.stat().st_size==record['bytes'],f'Cached source size mismatch: {path}';cached+=1
 else:missing_bytes+=record['bytes']
 records.append(record)
for p in (OLD/'direct_source').glob('builder_*.py'):(O/p.name).write_bytes(p.read_bytes())
for p in (OLD/'direct_source').glob('*_obs.parquet'):
 target=O/p.name
 if not target.exists():target.symlink_to(p)
pd.DataFrame(records).sort_values('bytes').to_csv(O/'download_inventory.tsv',sep='\t',index=False)
(M/'source_count.txt').write_text(str(len(records))+'\n')
summary=dict(datasets=len(records),cached_source_files=cached,new_source_download_bytes=missing_bytes,unique_additional_cells=int(len(needed)),seeds=3,cells_per_seed=12800000,preserved_prefix_cells=6400000)
save(M/'preparation_summary.json',summary);print('SOURCE_REUSE',json.dumps(summary),flush=True)
# Data preparation only; dispatch_data.py submits bounded extraction and assembly.
print('READY_FOR_DATA_DISPATCH',flush=True)
