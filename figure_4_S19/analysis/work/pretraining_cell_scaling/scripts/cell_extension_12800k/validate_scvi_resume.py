from pathlib import Path
import tempfile, os, json
import numpy as np, anndata as ad, scvi, torch
scvi.settings.seed=20260821
x=ad.AnnData(np.random.default_rng(1).poisson(2,(128,20)).astype('float32'))
scvi.model.SCVI.setup_anndata(x)
destination=Path(tempfile.mkdtemp(prefix='scvi_resume_'))
def run(epochs):
    model=scvi.model.SCVI(x,n_hidden=16,n_latent=4,n_layers=1)
    from lightning.pytorch.callbacks import Callback
    recovery = destination / 'lightning_recovery'
    recovery.mkdir(exist_ok=True)
    class RecoveryCheckpoint(Callback):
        def on_train_epoch_end(self, trainer, pl_module):
            temporary = recovery / 'last.tmp.ckpt'
            trainer.save_checkpoint(str(temporary))
            os.replace(temporary, recovery / 'last.ckpt')
    callback = RecoveryCheckpoint()
    resume = recovery / 'last.ckpt'
    from functools import partial
    base_runner = model._train_runner_cls
    class RecoveryRunner(base_runner):
        def __call__(self):
            self.trainer.fit = partial(self.trainer.fit, ckpt_path=str(resume) if resume.exists() else None)
            return super().__call__()
    model._train_runner_cls = RecoveryRunner
    model.train(max_epochs=epochs,train_size=1.0,validation_size=None,batch_size=32,accelerator='cpu',devices=1,early_stopping=False,enable_progress_bar=False,callbacks=[callback],enable_checkpointing=False)
    return torch.load(resume,map_location='cpu',weights_only=False)
a=run(1); b=run(2)
assert b['global_step']>a['global_step'] and b['epoch']>a['epoch']
assert b['optimizer_states']
print('SCVI_RESUME_PASSED',a['global_step'],b['global_step'],flush=True)
