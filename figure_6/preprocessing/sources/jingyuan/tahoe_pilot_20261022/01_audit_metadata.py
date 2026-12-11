#!/usr/bin/env python3
import ast, collections, datetime, json, pathlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.dataset as ds
ROOT=pathlib.Path('/n/holylabs/rongma_lab/Lab/scaling_law')
WORK=ROOT/'jingyuan/tahoe_pilot_20261022'
DATA=ROOT/'data/Tahoe-100M'
OUT=WORK/'metadata_audit'; OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'SUCCESS.json').exists():
 print('Audit already complete'); raise SystemExit(0)
samples=pd.read_parquet(DATA/'metadata/sample_metadata.parquet')
drugs=pd.read_parquet(DATA/'metadata/drug_metadata.parquet')
lines=pd.read_parquet(DATA/'metadata/cell_line_metadata.parquet')
assert samples['sample'].is_unique and drugs['drug'].is_unique
parsed=[]
for raw in samples.drugname_drugconc:
 terms=ast.literal_eval(raw)
 parsed.append({'n_agents':len(terms),'agent':str(terms[0][0]).strip(),'dose':float(terms[0][1]),'unit':str(terms[0][2])})
samples=pd.concat([samples,pd.DataFrame(parsed)],axis=1)
samples.to_csv(OUT/'samples.csv',index=False)
drugs.to_csv(OUT/'drugs.csv',index=False)
line_map=lines[['cell_name','Cell_ID_Cellosaur','Organ']].drop_duplicates()
assert not line_map.cell_name.duplicated().any()
line_map.to_csv(OUT/'cell_lines.csv',index=False)
parts=[]; filters=collections.Counter(); total=0
reader=pq.ParquetFile(DATA/'metadata/obs_metadata.parquet')
scanner=ds.dataset(DATA/'metadata/obs_metadata.parquet',format='parquet').scanner(columns=['sample','plate','cell_name','cell_line','pass_filter','tscp_count','gene_count'],filter=ds.field('plate').isin(['plate6','plate14']),batch_size=250000,use_threads=True)
for i,batch in enumerate(scanner.to_batches()):
 df=batch.to_pandas(); total+=len(df)
 filters.update(df.pass_filter.astype(str).value_counts().to_dict())
 df=df[df.pass_filter.astype(str).eq('full')].copy()
 for c in ['cell_name','cell_line']: df[c]=df[c].astype(str)
 df['umi_ge1000']=(df.tscp_count>=1000).astype('int32')
 df['umi_ge2000']=(df.tscp_count>=2000).astype('int32')
 group=df.groupby(['sample','plate','cell_name','cell_line'],observed=True,dropna=False).agg(n_cells=('tscp_count','size'),umi_sum=('tscp_count','sum'),gene_sum=('gene_count','sum'),n_umi_ge1000=('umi_ge1000','sum'),n_umi_ge2000=('umi_ge2000','sum')).reset_index()
 parts.append(group)
 if (i+1)%20==0: print(datetime.datetime.now().isoformat(),total,'observations scanned',flush=True)
counts=pd.concat(parts,ignore_index=True).groupby(['sample','plate','cell_name','cell_line'],observed=True,dropna=False).sum().reset_index()
counts['mean_umi']=counts.umi_sum/counts.n_cells
counts['mean_genes']=counts.gene_sum/counts.n_cells
counts=counts.merge(samples[['sample','plate','drug','drugname_drugconc','n_agents','agent','dose','unit']],on=['sample','plate'],how='left',validate='many_to_one',indicator=True)
assert counts['_merge'].eq('both').all(); counts=counts.drop(columns='_merge')
counts=counts.merge(line_map,left_on=['cell_name','cell_line'],right_on=['cell_name','Cell_ID_Cellosaur'],how='left',validate='many_to_one')
assert counts.Organ.notna().all()
assert counts.n_cells.sum()==filters['full']
counts.to_csv(OUT/'condition_counts.csv',index=False)
summary={'source_observations_total':reader.metadata.num_rows,'scope_plates':['plate6','plate14'],'observations_in_scope':total,'filter_counts':dict(filters),'full_cells':int(counts.n_cells.sum()),'cell_lines_full':int(counts.cell_name.nunique()),'conditions_by_sample_and_line':len(counts),'null_organs':int(counts.Organ.isna().sum()),'selection_uses_expression':False,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(OUT/'SUCCESS.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
