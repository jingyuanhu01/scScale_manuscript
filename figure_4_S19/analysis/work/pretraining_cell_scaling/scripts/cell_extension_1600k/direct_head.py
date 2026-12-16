from pathlib import Path
import pandas as pd,requests,concurrent.futures,json
R=Path('@ROOT@/work/pretraining_cell_scaling'); O=R/'manifests/cell_extension_1600k/direct_source'
df=pd.read_parquet(O/'datasets.parquet'); base='https://cellxgene-census-public-us-west-2.s3.us-west-2.amazonaws.com/cell-census/2023-05-15/h5ads/'
def head(row):
 url=base+row.dataset_h5ad_path; response=requests.head(url,timeout=30); response.raise_for_status()
 return dict(dataset_id=row.dataset_id,url=url,bytes=int(response.headers['Content-Length']),etag=response.headers.get('ETag',''),needed_cells=int(row.needed_cells))
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex: records=list(ex.map(head,df.itertuples()))
pd.DataFrame(records).sort_values('bytes').to_csv(O/'download_inventory.tsv',sep='\t',index=False)
print(json.dumps(dict(files=len(records),total_GB=sum(x['bytes'] for x in records)/1e9,max_GB=max(x['bytes'] for x in records)/1e9),indent=2))
