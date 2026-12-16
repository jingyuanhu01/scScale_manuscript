from pathlib import Path
import json
import pandas as pd
import anndata as ad
import numpy as np
R=Path('@ROOT@/work/pretraining_cell_scaling');M=R/'manifests/all_sctab';E=R/'direct_extracted_all_sctab'
obs=pd.read_parquet(M/'eligible_sctab_obs.parquet',columns=['soma_joinid','dataset_id'])
inv=pd.read_csv(M/'direct_source/download_inventory.tsv',sep='\t')
reference=ad.read_h5ad(R/'data/nested_raw/seed_0/sctab_seed0_n888000_raw.h5ad',backed='r')
records=[]
assert obs.soma_joinid.is_unique and len(obs)==22190622
for row in inv.itertuples():
 path=E/f'{row.dataset_id}.h5ad';report=json.loads((E/f'{row.dataset_id}.json').read_text())
 assert report['exact_reference_counts'] and report['metadata_order_verified']
 a=ad.read_h5ad(path,backed='r');expected=np.sort(obs.loc[obs.dataset_id==row.dataset_id,'soma_joinid'].to_numpy())
 assert np.array_equal(a.obs.soma_joinid.to_numpy(),expected) and a.var_names.equals(reference.var_names)
 assert a.shape==(len(expected),19331) and a.obs_names.is_unique
 records.append(dict(dataset_id=row.dataset_id,cells=len(expected),genes=a.n_vars,path=str(path),bytes=path.stat().st_size))
 a.file.close()
reference.file.close()
assert sum(x['cells'] for x in records)==22190622
pd.DataFrame(records).to_csv(M/'validated_shards.tsv',sep='\t',index=False)
(M/'_SUCCESS').write_text('All 22190622 eligible cells verified in per-source raw-count matrices.\n')
print('ALL_SCTAB_VERIFIED',len(records),sum(x['cells'] for x in records),flush=True)
