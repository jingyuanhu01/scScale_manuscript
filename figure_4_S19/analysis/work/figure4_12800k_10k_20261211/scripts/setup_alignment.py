"""Build independent scGPT/scVI alignment packages; prepare data only after audit PASS."""
from pathlib import Path
import json,hashlib,os,sys,py_compile
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
J=B.parent
OLD=Path('@ROOT@/assets/legacy/foundation_model_pipeline_extension/extension_1600k_v2')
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
  base=B/'encoders'/family; align=base/'alignment'; old=OLD/'encoders'/family
  for sub in ['scripts','alignment/scripts','data']: (base/sub).mkdir(parents=True,exist_ok=True)
  for sub in ['outputs','alignment/outputs','alignment/runs']:
   dest=W/'encoders'/family/sub;dest.mkdir(parents=True,exist_ok=True);link(base/sub,dest)
  link(align/'data/cohort_v1',W/'data/cohort')
  original={r['model_id']:r for r in read(old/'alignment/checkpoints.json')}; rows=[]
  cells=sorted([r for r in inv['cell_checkpoints'] if r['encoder']==family],key=lambda r:(r['n_cells'],r['seed']))
  assert len(cells)==42 and all(r['status']=='VERIFIED' for r in cells)
  paths=[(Path(r['resolved_path']),r['current_sha256'],r['n_cells'],r['seed'],1.,r['origin']) for r in cells]
  for r in inv['umi_checkpoints']:
   if r['relative_path'].startswith(family+'_checkpoints/'):
    p=Path(r['resolved_path']);mid=p.parent.parent.name if family=='scvi' else p.parent.name;o=original[mid]
    paths.append((p,r['sha256'],o['n_cells'],o['sampling_seed'],o['retention_rate'],'rescued_original'))
  assert len(paths)==60
  for p,h,n,seed,rate,origin in paths:
   assert sha(p)==h
   folder=p.parent.parent if family=='scvi' else p.parent;mid=folder.name
   r=dict(original.get(mid,{}));r.update(index=len(rows),model_id=mid,path=str(p),sha256=h,n_cells=n,sampling_seed=seed,pretraining_seed=seed,retention_rate=rate,origin=origin)
   if family=='scgpt':
    r.update(config_path=str(folder/'config.json'),vocab_path=str(folder/'vocab.json'));assert Path(r['config_path']).exists() and Path(r['vocab_path']).exists()
   else:r.update(saved_model_dir=str(p.parent))
   rows.append(r)
  write(align/'checkpoints.json',rows);write(align/'head_runs.json',[dict(index=i,checkpoint_index=i,model_id=r['model_id'],head_seed=2026092501,run_id=r['model_id']+'_head0') for i,r in enumerate(rows)])
  common=(old/'alignment/scripts/common.py').read_text().replace("'test':5000","'test':10000")
  (align/'scripts/common.py').write_text(common)
  (align/'scripts/model.py').write_text((old/'alignment/scripts/model.py').read_text())
  trainer=(J/'geneformer_pretraining_alignment/scripts/03_train.py').read_text().replace('526592','461056').replace('Linear256x512','Linear128x512').replace("map_location='cpu')","map_location='cpu',weights_only=False)")
  (align/'scripts/03_train.py').write_text(trainer)
  (align/'scripts/text_features.py').write_text((J/'geneformer_pretraining_alignment/scripts/02_features.py').read_text())
  source=(old/'scripts/features.py').read_text().replace('18000','23000')
  (base/'scripts/features.py').write_text(source)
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
