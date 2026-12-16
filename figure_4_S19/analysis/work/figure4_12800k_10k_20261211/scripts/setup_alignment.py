"""Build independent scGPT/scVI alignment packages; prepare data only after audit PASS."""
from pathlib import Path
import json,hashlib,os,sys,py_compile
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
J=B.parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def write(p,z):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(z,indent=2)+'\n');q.replace(p)
def link(p,s):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.is_symlink() and not p.exists():p.symlink_to(s)
 assert p.resolve()==s.resolve(),str(p)
def build():
 inv=read(W/'ENCODER_INVENTORY.json')
 for family in ['scgpt','scvi']:
  base=B/'encoders'/family; align=base/'alignment'
  for sub in ['scripts','alignment/scripts','data']: (base/sub).mkdir(parents=True,exist_ok=True)
  for sub in ['outputs','alignment/outputs','alignment/runs']:
   dest=W/'encoders'/family/sub;dest.mkdir(parents=True,exist_ok=True);link(base/sub,dest)
  link(align/'data/cohort_v1',W/'data/cohort')
  rows=[]
  cells=sorted([r for r in inv['cell_checkpoints'] if r['encoder']==family],key=lambda r:(r['n_cells'],r['seed']))
  assert len(cells)==42 and all(r['status']=='VERIFIED' for r in cells)
  paths=[(Path(r['resolved_path']),r['current_sha256'],r['n_cells'],r['seed'],1.,r['origin']) for r in cells]
  for r in inv['umi_checkpoints']:
   if r['relative_path'].startswith(family+'_checkpoints/'):
    p=Path(r['resolved_path'])
    paths.append((p,r['sha256'],r['n_cells'],r['sampling_seed'],r['retention_rate'],'pretraining'))
  assert len(paths)==60
  for p,h,n,seed,rate,origin in paths:
   assert sha(p)==h
   folder=p.parent.parent if family=='scvi' else p.parent;mid=folder.name
   r={};r.update(index=len(rows),model_id=mid,path=str(p),sha256=h,n_cells=n,sampling_seed=seed,pretraining_seed=seed,retention_rate=rate,origin=origin)
   if family=='scgpt':
    r.update(config_path=str(folder/'config.json'),vocab_path=str(folder/'vocab.json'));assert Path(r['config_path']).exists() and Path(r['vocab_path']).exists()
   else:r.update(saved_model_dir=str(p.parent))
   rows.append(r)
  write(align/'checkpoints.json',rows);write(align/'head_runs.json',[dict(index=i,checkpoint_index=i,model_id=r['model_id'],head_seed=2026092501,run_id=r['model_id']+'_head0') for i,r in enumerate(rows)])
  # Keep the packaged sources with their materialized paths.
  for name in ('common.py','model.py','03_train.py','text_features.py'):
   assert (align/'scripts'/name).is_file(),name
  assert (base/'scripts/features.py').is_file()
  files={str(p.relative_to(align)):sha(p) for p in (align/'scripts').glob('*.py')}
  native=J/'pretraining_cell_scaling/scripts/09_embed_dogma_scgpt.py'
  write(align/'scripts_manifest.json',{'files':files,'external':{str(base/'scripts/features.py'):sha(base/'scripts/features.py'),str(native):sha(native)}})
  for p in list((align/'scripts').glob('*.py'))+list((base/'scripts').glob('*.py')):py_compile.compile(str(p),doraise=True)
 write(B/'ALIGNMENT_BUILD.json',{'status':'PASS','families':['scgpt','scvi'],'checkpoints_per_family':60,'geneformer_dependency':False,'cohort_cells':23000,'stage':'source and checkpoint validation; GPU smoke still required'})
def prepare():
 import anndata as ad,pandas as pd,numpy as np
 from scipy import sparse
 cohort=W/'data/cohort';receipt=read(cohort/'COMPLETE.json');assert receipt['status']=='PASS' and receipt['splits']=={'train':8000,'validation':5000,'test':10000}
 for f,h in receipt['files'].items():assert sha(cohort/f)==h,(f,'cohort changed')
 for seed in range(3):
  p=W/'audits'/f'profiles_seed{seed}.json';r=read(p);assert r['status']=='PASS' and r['rows_scanned']==12800000 and sha(p)==receipt['pretraining_audits'][seed]
 a=ad.read_h5ad(cohort/'counts.h5ad');panel=pd.read_csv(J/'pretraining_cell_scaling/manifests/pca/sctab_hvg_2000.tsv',sep='\t').feature_id.astype(str).tolist();assert len(panel)==2000
 a.var_names=a.var.feature_id.astype(str);x=sparse.csr_matrix(a[:,panel].X);assert np.isfinite(x.data).all() and (x.data>=0).all()
 assert (x.getnnz(axis=1)>0).all(),'Empty scGPT/scVI panel cell; do not silently drop test cells'
 for family in ['scgpt','scvi']:
  base=B/'encoders'/family;p=base/'data'/f'{family}_panel_counts.npz';target=W/'encoders'/family/'data'/p.name;target.parent.mkdir(parents=True,exist_ok=True);sparse.save_npz(target,x);link(p,target)
  write(p.with_suffix('.json'),{'sha256':sha(p),'cell_ids_sha256':sha(cohort/'cells.parquet'),'panel_genes':panel})
 write(B/'ALIGNMENT_INPUTS_READY.json',{'status':'PASS','cohort_sha256':sha(cohort/'COMPLETE.json'),'families':['scgpt','scvi'],'checkpoints_per_family':60,'no_geneformer_dependency':True})
if __name__=='__main__':
 if '--build' in sys.argv:build()
 else:prepare()
