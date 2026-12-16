from pathlib import Path
import json,os,shutil
import pandas as pd
import requests
R=Path('@ROOT@/work/pretraining_cell_scaling')
M=R/'manifests/all_sctab'; O=M/'direct_source'
old=R/'manifests/cell_extension_6400k/direct_source'
obs=pd.read_parquet(M/'eligible_sctab_obs.parquet',columns=['soma_joinid','dataset_id'])
assert len(obs)==22190622 and obs.soma_joinid.is_unique
counts=obs.groupby('dataset_id',observed=True).size()
prior=pd.read_csv(old/'download_inventory.tsv',sep='\t').set_index('dataset_id')
datasets=pd.read_parquet(old/'datasets.parquet')
if set(counts.index)-set(datasets.dataset_id):
 import cellxgene_census
 with cellxgene_census.open_soma(census_version='2023-05-15') as c:
  datasets=c['census_info']['datasets'].read().concat().to_pandas()
datasets=datasets[datasets.dataset_id.isin(counts.index)].copy()
assert set(datasets.dataset_id)==set(counts.index)
datasets.to_parquet(O/'datasets.parquet',index=False)
for pattern in ['builder_*.py','*_obs.parquet','*_reference32.h5ad']:
 for src in old.glob(pattern):
  dest=O/src.name
  if not dest.exists():dest.symlink_to(src)
records=[];missing=0;cached=0
for row in datasets.itertuples():
 if row.dataset_id in prior.index:
  rec=prior.loc[row.dataset_id].to_dict();rec['dataset_id']=row.dataset_id
 else:
  url='https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2023-05-15/h5ads/'+row.dataset_h5ad_path
  h=requests.head(url,timeout=60);h.raise_for_status()
  rec=dict(dataset_id=row.dataset_id,url=url,bytes=int(h.headers['Content-Length']),etag=h.headers.get('ETag',''))
 rec['needed_cells']=int(counts[row.dataset_id]);rec['bytes']=int(rec['bytes'])
 path=R/'source_h5ad_2023-05-15'/f'{row.dataset_id}.h5ad'
 if path.exists():
  assert path.stat().st_size==rec['bytes'];cached+=1
 else:missing+=rec['bytes']
 records.append(rec)
assert sum(x['needed_cells'] for x in records)==22190622
pd.DataFrame(records).sort_values('bytes').to_csv(O/'download_inventory.tsv',sep='\t',index=False)
summary=dict(cells=22190622,datasets=len(records),cached_source_files=cached,missing_download_bytes=missing,format='per-dataset sparse H5AD, frozen 19331-gene universe',source_version='2023-05-15')
(M/'preparation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
