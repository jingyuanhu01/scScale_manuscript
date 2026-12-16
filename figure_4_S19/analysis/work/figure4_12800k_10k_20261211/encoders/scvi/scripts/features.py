"""Frozen scVI posterior-mean features on the original cells, then matched heads."""
from pathlib import Path
import sys,argparse,importlib.util,time
import numpy as np,pandas as pd,torch,anndata as ad,scvi
from scipy import sparse
BASE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(BASE/'alignment/scripts'))
from common import *
from model import Head,project

def verify():
 verify_code()

def extract(i):
 r=specs()[i];dest=feature_path(i);done=dest.with_suffix('.json')
 if done.exists():assert sha(dest)==read(done)['sha256'];return
 assert torch.cuda.is_available() and sha(r['path'])==r['sha256']
 md=read(BASE/'data/scvi_panel_counts.json');p=BASE/'data/scvi_panel_counts.npz';assert sha(p)==md['sha256'];cells=pd.read_parquet(D/'cells.parquet');assert sha(D/'cells.parquet')==md['cell_ids_sha256']
 x=sparse.load_npz(p);data=ad.AnnData(x,obs=pd.DataFrame(index=cells.soma_joinid.astype(str)),var=pd.DataFrame(index=md['panel_genes']))
 scvi.model.SCVI.setup_anndata(data);scvi.settings.seed=2026092500
 model=scvi.model.SCVI.load(r['saved_model_dir'],adata=data,accelerator='gpu',device=1)
 assert model.adata.n_vars==2000 and model.module.n_latent==128
 assert list(model.adata.var_names)==md['panel_genes']
 model.module.eval();model.module.requires_grad_(False);state={k:v.detach().clone() for k,v in model.module.state_dict().items()}
 idx=np.arange(16);first=model.get_latent_representation(indices=idx,give_mean=True,batch_size=16);again=model.get_latent_representation(indices=idx,give_mean=True,batch_size=8)
 assert np.allclose(first,again,atol=2e-5,rtol=2e-5),'posterior means depend on batch grouping'
 clock=time.time();vectors=np.asarray(model.get_latent_representation(data,give_mean=True,batch_size=256),dtype=np.float32)
 assert vectors.shape==(23000,128) and np.isfinite(vectors).all()
 assert np.count_nonzero(vectors.var(0)>1e-12)>0,'constant posterior-mean representation'
 assert all(torch.equal(v,model.module.state_dict()[k]) for k,v in state.items()),'encoder state changed during extraction'
 dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_name(dest.stem+'.tmp.npz');np.savez(tmp,ids=cells.soma_joinid.to_numpy(),vectors=vectors);tmp.replace(dest)
 write(done,dict(status='PASS',sha256=sha(dest),checkpoint_sha256=r['sha256'],cells=23000,embedding_dim=128,pooling='scVI posterior mean z; give_mean=True; no L2 normalization before alignment',encoder_frozen_verified=True,batch_independence_verified=True,gene_order_verified=True,scvi_version=scvi.__version__,torch_version=torch.__version__,seconds=time.time()-clock))
 del model,state,data;torch.cuda.empty_cache();print('SCVI_FEATURE_COMPLETE',i,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();verify();extract(a.index)
 s=importlib.util.spec_from_file_location('head_training',B/'scripts/03_train.py');trainer=importlib.util.module_from_spec(s);s.loader.exec_module(trainer)
 if a.smoke:trainer.smoke()
 trainer.train(a.index);run=read(B/'head_runs.json')[a.index];head_path=R/run['run_id']/'best_head.pt';z=torch.load(head_path,map_location='cpu',weights_only=False);head=Head().cuda();head.load_state_dict(z['model']);v=project(head,np.load(feature_path(a.index))['vectors']);assert v.shape==(23000,768) and np.isfinite(v).all()
 bank=BASE/'outputs/aligned';bank.mkdir(parents=True,exist_ok=True);dest=bank/f'checkpoint_{a.index:02d}.npy';np.save(dest,v);write(dest.with_suffix('.json'),dict(status='PASS',sha256=sha(dest),head_sha256=sha(head_path),selected_step=z['step'],cohort_sha256=sha(D/'cells.parquet')));print('SCVI_ALIGNMENT_COMPLETE',a.index,flush=True)
if __name__=='__main__':main()
