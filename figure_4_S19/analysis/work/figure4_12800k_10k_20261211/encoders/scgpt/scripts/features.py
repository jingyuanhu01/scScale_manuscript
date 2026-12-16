"""Extract frozen scGPT CLS vectors and train the original head protocol."""
import sys,importlib.util,argparse,time,json,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy import sparse
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'alignment/scripts'))
from common import *
UPSTREAM=PRE/'scripts/09_embed_dogma_scgpt.py'
s=importlib.util.spec_from_file_location('native_scgpt',UPSTREAM);native=importlib.util.module_from_spec(s);s.loader.exec_module(native)
from scgpt.data_collator import DataCollator
from scgpt.tokenizer import GeneVocab
from torch.utils.data import DataLoader
from model import Head,project

def verify():
 verify_code()

def extract(i):
 dest=feature_path(i);done=dest.with_suffix('.json');r=specs()[i]
 if done.exists():assert sha(dest)==read(done)['sha256'];return
 assert torch.cuda.is_available();cfg=read(Path(r['config_path']));assert sha(r['path'])==r['sha256'];vocab=GeneVocab.from_dict(read(Path(r['vocab_path'])));vocab.set_default_index(vocab[cfg['pad_token']])
 md=read(BASE/'data/scgpt_panel_counts.json');p=BASE/'data/scgpt_panel_counts.npz';assert sha(p)==md['sha256'];matrix=sparse.load_npz(p);cells=pd.read_parquet(D/'cells.parquet');assert sha(D/'cells.parquet')==md['cell_ids_sha256']
 gene_ids=np.array([vocab[g] for g in md['panel_genes']],dtype=np.int64)
 ds=native.SparseExpressionDataset(matrix,gene_ids,vocab[cfg['cls_token']],cfg['pad_value'])
 collator=DataCollator(do_padding=True,pad_token_id=vocab[cfg['pad_token']],pad_value=cfg['pad_value'],do_mlm=False,do_binning=True,mlm_probability=cfg['mask_ratio'],mask_value=cfg['mask_value'],max_length=cfg['max_length'],sampling=False,keep_first_n_tokens=1)
 # Binning uses random tie resolution: freeze the same seed for every checkpoint.
 np.random.seed(2026092500);torch.manual_seed(2026092500)
 model=native.make_model(vocab,cfg);z=torch.load(r['path'],map_location='cpu',weights_only=False);model.load_state_dict(z['model'],strict=True);del z;model.requires_grad_(False);model.cuda().eval()
 def encode(batch):
  genes=batch['gene'].cuda();expr=batch['expr'].cuda()
  with torch.inference_mode():v=torch.nn.functional.normalize(model._encode(genes,expr,genes.eq(vocab[cfg['pad_token']]))[:,0,:],dim=1)
  return v.cpu().numpy()
 # Batch independence check with identical already-binned tokens (no RNG change).
 batch=collator([ds[j] for j in range(16)]);v1=encode(batch);subset={k:v[:8] for k,v in batch.items() if isinstance(v,torch.Tensor)};v2=encode(subset);assert np.allclose(v1[:8],v2,atol=2e-5,rtol=2e-5),'batch-dependent CLS vectors'
 np.random.seed(2026092500);torch.manual_seed(2026092500)
 loader=DataLoader(ds,batch_size=32,shuffle=False,collate_fn=collator,num_workers=0);vectors=np.empty((23000,128),np.float32);offset=0;t=time.time()
 for batch in loader:
  v=encode(batch);vectors[offset:offset+len(v)]=v;offset+=len(v)
  if offset%2048==0:print('SCGPT_FEATURE',i,offset,23000,'seconds',round(time.time()-t),flush=True)
 assert offset==23000 and np.isfinite(vectors).all() and np.max(abs(np.linalg.norm(vectors,axis=1)-1))<1e-5
 assert np.count_nonzero(vectors.var(0)>1e-10)>=12
 dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.stem+'.tmp.npz');np.savez(tmp,ids=cells.soma_joinid.to_numpy(),vectors=vectors);tmp.replace(dest)
 write(done,dict(status='PASS',sha256=sha(dest),checkpoint_sha256=r['sha256'],cells=23000,embedding_dim=128,preprocessing='native scGPT DataCollator; fixed panel; deterministic binning seed; CLS L2; float32 eval',binning_seed=2026092500,batch_independence_verified=True,seconds=time.time()-t));del model;torch.cuda.empty_cache();print('SCGPT_FEATURE_COMPLETE',i,flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--index',type=int,required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();verify();extract(a.index)
 s=importlib.util.spec_from_file_location('head_training',B/'scripts/03_train.py');trainer=importlib.util.module_from_spec(s);s.loader.exec_module(trainer)
 if a.smoke:trainer.smoke()
 trainer.train(a.index)
 r=read(B/'head_runs.json')[a.index];head_path=R/r['run_id']/'best_head.pt';z=torch.load(head_path,map_location='cpu',weights_only=False);head=Head().cuda();head.load_state_dict(z['model']);vectors=project(head,np.load(feature_path(a.index))['vectors']);assert vectors.shape==(23000,768) and np.isfinite(vectors).all()
 bank=BASE/'outputs/aligned';bank.mkdir(parents=True,exist_ok=True);dest=bank/f'checkpoint_{a.index:02d}.npy';np.save(dest,vectors);write(dest.with_suffix('.json'),dict(status='PASS',sha256=sha(dest),head_sha256=sha(head_path),selected_step=z['step'],cohort_sha256=sha(D/'cells.parquet')));print('SCGPT_ALIGNMENT_COMPLETE',a.index,flush=True)
if __name__=='__main__':main()
