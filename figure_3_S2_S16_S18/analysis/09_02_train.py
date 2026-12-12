"""Train an independent count-based scVI model and export its task outputs."""
import argparse, os, time, platform
os.environ.setdefault('MPLBACKEND','Agg')
import anndata as ad
import numpy as np
import pandas as pd
import scvi, torch
from scipy import sparse
from common import *

def run(index):
    jobs=pd.read_csv(WORK/'manifests/jobs.csv');row=jobs.iloc[index];out=output_path(row)
    if (out/'SUCCESS').exists():print('Complete',index,flush=True);return
    out.mkdir(parents=True,exist_ok=True);start=time.time()
    data_dir=WORK/'inputs'/row.cohort
    counts=sparse.load_npz(view_path(row)).astype('float32')
    meta=pd.read_csv(data_dir/'metadata.csv.gz').set_index('cell_id');genes=pd.read_csv(data_dir/'genes.csv').gene.astype(str)
    data=ad.AnnData(X=counts,obs=meta,var=pd.DataFrame(index=genes.to_numpy()))
    totals=np.asarray(counts.sum(1)).ravel();valid=totals>0
    fitdata=data[valid].copy()
    scvi.settings.seed=SEED+int(row.training_seed);torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','4')))
    scvi.model.SCVI.setup_anndata(fitdata)
    model=scvi.model.SCVI(fitdata,n_latent=30,n_hidden=128,n_layers=2,dropout_rate=.1,gene_likelihood='nb',dispersion='gene')
    max_epochs=3 if os.environ.get('F3S_PILOT')=='1' else 400
    model.train(max_epochs=max_epochs,accelerator='gpu' if torch.cuda.is_available() else 'cpu',devices=1,train_size=.9,validation_size=.1,batch_size=256,early_stopping=True,early_stopping_patience=45,check_val_every_n_epoch=1,enable_progress_bar=False,plan_kwargs={'lr':1e-3},log_every_n_steps=50)
    # All cells retained for comparison. Zero-count cells are never used for fitting.
    latent=model.get_latent_representation(adata=data,batch_size=512)
    assert latent.shape==(len(meta),30) and np.isfinite(latent).all()
    np.savez_compressed(out/'latent.npz',scores=latent,cell_id=meta.index.to_numpy(dtype=str),zero_count=~valid)
    if row.cohort!='separation':
        decoded=np.empty(counts.shape,dtype='float32')
        for first in range(0,len(meta),256):
            indices=np.arange(first,min(first+256,len(meta)))
            decoded[indices]=model.get_normalized_expression(adata=data,indices=indices,library_size=1,n_samples=20,batch_size=64,return_numpy=True)
        assert decoded.shape==counts.shape and np.isfinite(decoded).all() and np.all(decoded>=0)
        np.savez_compressed(out/'decoded.npz',expression=decoded.astype('float32'),gene=genes.to_numpy(dtype=str))
    for key,value in model.history.items():
        if hasattr(value,'to_csv'):value.to_csv(out/f'history_{key}.csv')
    if row.cohort=='deg':
        de=[]
        for label in TYPES:
            table=model.differential_expression(adata=data,idx1=(data.obs.Cell_type.to_numpy()==label),idx2=np.isin(data.obs.Cell_type.to_numpy(),[x for x in TYPES if x!=label]),mode='change',delta=.25,fdr_target=.05,n_samples_overall=5000,batch_size=128,silent=True)
            table.insert(0,'gene',table.index);table.insert(1,'Cell_type',label);de.append(table.reset_index(drop=True))
        pd.concat(de,ignore_index=True).to_csv(out/'differential_expression.csv.gz',index=False)
    checkpoint=model_path(row);checkpoint.parent.mkdir(parents=True,exist_ok=True);model.save(checkpoint,overwrite=True)
    val=model.history.get('elbo_validation');train=model.history.get('elbo_train')
    audit=dict(job=row.to_dict(),configuration=dict(n_latent=30,n_hidden=128,n_layers=2,dropout=.1,likelihood='nb',max_epochs=max_epochs,early_stopping_patience=45,batch_size=256,train_size=.9,technical_covariates=None),scvi_version=scvi.__version__,torch_version=torch.__version__,python_version=platform.python_version(),accelerator='gpu' if torch.cuda.is_available() else 'cpu',device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.node(),epochs=len(train),validation_elbo_best=float(val.min().iloc[0]),validation_elbo_last=float(val.iloc[-1,0]),excluded_zero_count_training_cells=int((~valid).sum()),elapsed_seconds=time.time()-start,model_path=str(checkpoint),matrix_sha256=sha(view_path(row)),seed=SEED+int(row.training_seed),reference_used_for_query_training=False,training_script_sha256=sha(Path(__file__)),common_script_sha256=sha(Path(__file__).with_name('common.py')))
    assert audit['matrix_sha256']==row.matrix_sha256
    dump(out/'training_audit.json',audit);(out/'SUCCESS').write_text('validated\n');print('Completed',index,row.cohort,row.view_id,audit['elapsed_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.pilot:
        os.environ['F3S_PILOT']='1'
        jobs=pd.read_csv(WORK/'manifests/jobs.csv')
        for cohort in ('native','deg','network','separation'):
            matches=jobs[(jobs.cohort==cohort)&(jobs.training_seed==0)&(jobs.view_id=='snapshot_f015')]
            run(int(matches.iloc[0].job_index))
    else:run(a.index if a.index is not None else scheduler_index())
