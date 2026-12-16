"""Deterministic grounded conversations: no target facts in primary prompts."""
from chat_common import D as BASE,W as ALIGN,read,write,sha
from pathlib import Path
import urllib.request,zipfile,datetime,json,re
import numpy as np,pandas as pd,anndata as ad
from scipy import sparse

QUESTIONS={
 'cell_type':['What is the annotated cell type?','Identify the cell type.','Which cell type does this cell belong to?'],
 'tissue':['What tissue is this cell from?','Identify the tissue of origin.','Which tissue is annotated for this cell?'],
 'disease':['What is the sample disease annotation?','What disease status is recorded for this sample?','Report the disease annotation, without making a diagnosis.'],
 'description':['Describe this cell using its type and tissue.','Summarize the annotated identity and tissue of this cell.','Give a brief cell-type and tissue description.'],
 'genes':['List the five most abundant measured genes in this cell.','Which five measured genes have the largest counts?','Name the top five genes by measured abundance.'],
 'pathways':['Which three Reactome gene sets have the highest mean log-normalized expression in this cell?','Name the top three Reactome gene sets by mean log-normalized expression.','Which three Reactome gene sets rank highest by the specified expression score?'],
}
def main():
 out=BASE/'data/conversations';out.mkdir(parents=True,exist_ok=True)
 if (out/'COMPLETE.json').exists():return
 a=ad.read_h5ad(ALIGN/'data/cohort/counts.h5ad');cells=pd.read_parquet(ALIGN/'data/cohort/cells.parquet');assert np.array_equal(a.obs.soma_joinid,cells.soma_joinid)
 zip_path=BASE/'assets/ReactomePathways.gmt.zip';url='https://reactome.org/download/current/ReactomePathways.gmt.zip'
 zip_path.parent.mkdir(exist_ok=True,parents=True)
 if not zip_path.exists():
  tmp=zip_path.with_suffix('.tmp')
  request=urllib.request.Request(url,headers={'User-Agent':'scaling-law-research/1.0'})
  with urllib.request.urlopen(request,timeout=90) as response:
   payload=response.read()
  tmp.write_bytes(payload)
  with zipfile.ZipFile(tmp) as archive:
   assert archive.testzip() is None and any(n.endswith('.gmt') for n in archive.namelist()), 'Invalid Reactome archive'
  assert sha(tmp)=='8c1dbc8578431da5d2d5118262718c60b553a9be3398e93658daa069e4a9afd4','Provide the pinned Reactome archive'
  tmp.replace(zip_path)
 assert sha(zip_path)=='8c1dbc8578431da5d2d5118262718c60b553a9be3398e93658daa069e4a9afd4'
 write(BASE/'assets/reactome_source.json',dict(url=url,copied_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=sha(zip_path),note='Archived locally; do not redownload for this experiment.'))
 with zipfile.ZipFile(zip_path) as z:
  files=[n for n in z.namelist() if n.endswith('.gmt')];assert len(files)==1;lines=z.read(files[0]).decode().splitlines()
 symbols=a.var.feature_name.astype(str).tolist();mapping={}
 for j,s in enumerate(symbols):mapping.setdefault(s,[]).append(j)
 pathways=[]
 for line in lines:
  p=line.split('\t')
  if len(p)<3:continue
  ix=sorted({j for g in p[2:] for j in mapping.get(g,[])})
  # Avoid very small gene sets and extremely broad parent categories.
  if 15<=len(ix)<=200 and len(ix)/len(set(p[2:]))>=.5:pathways.append((p[0],p[1],ix))
 assert len(pathways)>=50,(len(pathways),'Reactome gene symbol mapping failed')
 names=[p[0] for p in pathways];rows=[];cols=[];vals=[]
 for k,(_,_,ix) in enumerate(pathways):
  rows.extend(ix);cols.extend([k]*len(ix));vals.extend([1./len(ix)]*len(ix))
 incidence=sparse.csr_matrix((vals,(rows,cols)),shape=(a.n_vars,len(pathways)),dtype=np.float32)
 x=sparse.csr_matrix(a.X,dtype=np.float32);tot=np.asarray(x.sum(1)).ravel();norm=x.multiply((1e4/np.maximum(tot,1))[:,None]).tocsr();norm.data=np.log1p(norm.data)
 scores=np.asarray((norm@incidence).toarray());topsets=np.argsort(-scores,axis=1,kind='stable')[:,:3]
 # No fitted normalization parameters, label-based gene selection, or cross-split pooling.
 records=[];facts=[];split_index={'train':0,'validation':1,'test':2}
 for i,r in enumerate(cells.to_dict('records')):
  row=x.getrow(i);order=np.argsort(-row.data,kind='stable')[:5];genes=[symbols[j] for j in row.indices[order]];sets=[names[j] for j in topsets[i]]
  f=dict(cell_type=str(r['cell_type']),tissue=str(r['tissue']),disease=str(r['disease']),genes=genes,pathways=sets)
  facts.append(dict(cell_index=i,soma_joinid=int(r['soma_joinid']),split=r['split'],**f))
  answers=dict(cell_type=f['cell_type'],tissue=f['tissue'],disease=f['disease'],description=f"The annotated cell type is {f['cell_type']}, and the annotated tissue is {f['tissue']}.",genes=', '.join(genes),pathways='; '.join(sets)+'. These are expression-based gene-set scores, not proof of pathway activation.')
  for task,variants in QUESTIONS.items():
   records.append(dict(cell_index=i,soma_joinid=int(r['soma_joinid']),split=r['split'],task=task,messages=[dict(role='user',content=variants[split_index[r['split']]]),dict(role='assistant',content=answers[task])],expected=f[task] if task in f else dict(cell_type=f['cell_type'],tissue=f['tissue'])))
  # Follow-up training; evaluation regenerates the first answer, never provides its ground truth.
  records.append(dict(cell_index=i,soma_joinid=int(r['soma_joinid']),split=r['split'],task='followup',messages=[dict(role='user',content=QUESTIONS['cell_type'][split_index[r['split']]]),dict(role='assistant',content=f['cell_type']),dict(role='user',content='And what tissue does this same cell come from?'),dict(role='assistant',content=f['tissue'])],expected=dict(cell_type=f['cell_type'],tissue=f['tissue'])))
 pd.DataFrame(facts).to_parquet(out/'facts.parquet',index=False)
 for split in split_index:
  with open(out/f'{split}.jsonl','w') as h:
   for r in records:
    if r['split']==split:h.write(json.dumps(r)+'\n')
 rng=np.random.default_rng(2026092901);subsets={}
 for split,n in [('train',128),('validation',64),('test',10000)]:
  ids=cells.index[cells.split.eq(split)].to_numpy();chosen=np.sort(rng.choice(ids,n,replace=False)).tolist();subsets[split]=chosen
 subsets['generation_test']=subsets['test'][:32];subsets['pilot_validation']=subsets['validation'][:16]
 write(out/'evaluation_subsets.json',subsets)
 write(out/'pathway_definition.json',dict(method='Mean log1p(CP10K) across mapped genes; descriptive score, not enrichment or causal activity.',gene_sets=[dict(name=p[0],identifier=p[1],genes=[symbols[j] for j in p[2]]) for p in pathways]))
 write(out/'COMPLETE.json',dict(status='PASS',cells=len(cells),examples_by_split={s:sum(r['split']==s for r in records) for s in split_index},tasks=list(QUESTIONS)+['followup'],cohort_sha256=sha(ALIGN/'data/cohort/cells.parquet'),reactome_sha256=sha(zip_path),files={p.name:sha(p) for p in out.iterdir() if p.is_file()},scope='Grounded factual generation and follow-up benchmark; not unrestricted biological reasoning.'))
 print('CONVERSATIONS COMPLETE',len(records),len(pathways),flush=True)
if __name__=='__main__':main()
