"""Prepare only the Geneformer branch; shared cohort and other encoders are read-only."""
from pathlib import Path
import json,hashlib,shutil,py_compile,importlib.util,sys,time
import numpy as np
import torch
from transformers import BertConfig,BertForMaskedLM
B=Path('@ROOT@/work/figure4_12800k_10k_20261211')
W=Path('@ROOT@/storage/figure4_12800k_10k_20261211')
J=B.parent;RESCUE=Path('@ROOT@/storage/pretraining_rescue_20261211')
OLD=J/'geneformer_pretraining_alignment'; BASE=B/'encoders/geneformer'; ALIGN=BASE/'alignment'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def write(p,z):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(z,indent=2)+'\n');q.replace(p)
def link(p,target):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() and not p.is_symlink():p.symlink_to(target)
 assert p.resolve()==target.resolve()
def main():
 cohort=W/'data/cohort';co=read(cohort/'COMPLETE.json');assert co['status']=='PASS' and co['splits']=={'train':8000,'validation':5000,'test':10000}
 for name,digest in co['files'].items():assert sha(cohort/name)==digest,name
 for seed in range(3):
  p=W/'audits'/f'profiles_seed{seed}.json';assert sha(p)==co['pretraining_audits'][seed] and read(p)['status']=='PASS'
 inv=read(W/'ENCODER_INVENTORY.json');old={r['model_id']:r for r in read(J/'geneformer_shared_chat/alignment/checkpoints.json')};rows=[];recovered=[]
 for r in sorted([r for r in inv['cell_checkpoints'] if r['encoder']=='geneformer'],key=lambda r:(r['n_cells'],r['seed'])):
  p=Path(r['resolved_path']);origin=r['origin']
  if r['status']=='VERIFIED':want=r['current_sha256']
  else:
   folder=RESCUE/f"retraining/outputs/n{r['n_cells']}/geneformer_checkpoints/sctab_seed{r['seed']}_n{r['n_cells']}_geneformer"
   assert (folder/'_SUCCESS').exists(),str(folder);p=folder/'model.pt';md=read(folder/'metadata.json');assert md['epochs']==10 and md['used_pretraining_cells']==r['n_cells'];want=md['checkpoint_sha256'];origin='fresh_missing_checkpoint_retraining';recovered.append(str(p))
  assert sha(p)==want,str(p)
  entry=dict(old.get(p.parent.name,{}));entry.update(index=len(rows),model_id=p.parent.name,path=str(p),sha256=want,n_cells=r['n_cells'],sampling_seed=r['seed'],pretraining_seed=r['seed'],retention_rate=1.,origin=origin);rows.append(entry)
 assert len(rows)==42
 for r in inv['umi_checkpoints']:
  if not r['relative_path'].startswith('geneformer_checkpoints/'):continue
  p=Path(r['resolved_path']);assert sha(p)==r['sha256'];entry=dict(old[p.parent.name]);entry.update(index=len(rows),path=str(p),sha256=r['sha256'],origin='rescued_original');rows.append(entry)
 assert len(rows)==60 and len(recovered)==6
 for sub in ['scripts','alignment/scripts']:(BASE/sub).mkdir(parents=True,exist_ok=True)
 for sub in ['outputs','alignment/outputs','alignment/runs']:
  dest=W/'encoders/geneformer'/sub;dest.mkdir(parents=True,exist_ok=True);link(BASE/sub,dest)
 link(ALIGN/'data/cohort_v1',cohort)
 write(ALIGN/'checkpoints.json',rows);write(ALIGN/'head_runs.json',[{'index':i,'checkpoint_index':i,'model_id':r['model_id'],'head_seed':2026092501,'run_id':r['model_id']+'_head0'} for i,r in enumerate(rows)])
 source=(OLD/'scripts/common.py').read_text().replace("B=ROOT/'geneformer_pretraining_alignment'","B=Path(__file__).resolve().parents[1]").replace("A=B/'assets'","A=ROOT/'geneformer_pretraining_alignment/assets'").replace("'test':5000","'test':10000")
 (ALIGN/'scripts/common.py').write_text(source)
 for name in ['model.py','03_train.py','02_features.py']:
  source=(OLD/'scripts'/name).read_text().replace("map_location='cpu')","map_location='cpu',weights_only=False)").replace('np.linspace(0,17999,24,dtype=int)',"np.linspace(0,len(z['ids'])-1,24,dtype=int)")
  (ALIGN/'scripts'/name).write_text(source)
 native=J/'pretraining_cell_scaling/scripts/12_geneformer_pipeline.py'
 write(ALIGN/'scripts_manifest.json',{'files':{str(p.relative_to(ALIGN)):sha(p) for p in (ALIGN/'scripts').glob('*.py')},'external':{str(native):sha(native)}})
 for p in (ALIGN/'scripts').glob('*.py'):py_compile.compile(str(p),doraise=True)
 # Reuse the already generated, immutable text bank from the same runtime/cohort.
 source_text=W/'encoders/scgpt/alignment/outputs/features_v1';text_meta=read(source_text/'text.json')
 assert text_meta['status']=='PASS' and text_meta['targets_sha256']==sha(cohort/'targets.json') and sha(source_text/'text.npz')==text_meta['sha256']
 dest=ALIGN/'outputs/features_v1';dest.mkdir(parents=True,exist_ok=True)
 for name in ['text.npz','text.json']:shutil.copyfile(source_text/name,dest/name)
 # Check strict load and finite weights for the recovered models before GPU submission.
 strict=[]
 for r in rows:
  if r['path'] not in recovered and r['index']!=0:continue
  z=torch.load(r['path'],map_location='cpu',weights_only=False);cfg=BertConfig.from_dict(z['config']);assert cfg.hidden_size==256 and cfg.num_hidden_layers==6
  model=BertForMaskedLM(cfg);model.load_state_dict(z['model'],strict=True);assert all(torch.isfinite(v).all() for v in model.state_dict().values());strict.append(r['model_id']);del model,z
 sys.path.insert(0,str(ALIGN/'scripts'))
 spec=importlib.util.spec_from_file_location('trainer',ALIGN/'scripts/03_train.py');trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer);trainer.unit()
 spec=importlib.util.spec_from_file_location('native',native);native_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(native_module)
 from scipy import sparse
 _,tokens,medians,_,_=native_module.dictionaries();ds=native_module.RankDataset(sparse.load_npz(cohort/'panel_counts.npz'),np.load(cohort/'totals.npy'),tokens,medians);z=np.load(cohort/'tokens.npz')
 for i in np.linspace(0,len(z['ids'])-1,24,dtype=int):assert np.array_equal(ds[i].numpy(),z['tokens'][z['offsets'][i]:z['offsets'][i+1]])
 write(B/'GENEFORMER_READY.json',{'status':'PASS','time':time.time(),'checkpoints':60,'cell_conditions':42,'umi_conditions':18,'recovered_verified':recovered,'strict_load_checked':strict,'tokenization_checks':24,'cohort_sha256':sha(cohort/'COMPLETE.json'),'text_sha256':text_meta['sha256'],'torch':torch.__version__,'no_other_branch_mutations':True})
 print('GENEFORMER_PREFLIGHT_PASS',len(rows),'checkpoints',flush=True)
if __name__=='__main__':main()
