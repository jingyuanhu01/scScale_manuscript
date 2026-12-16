"""Atomic epoch-boundary checkpoints with complete optimizer and RNG state."""
import os, random
from pathlib import Path
import numpy as np
import torch
def save(path, model, optimizer, scheduler, epoch, history, identity, progress=None):
    payload=dict(progress=progress,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,history=history,identity=identity,
                 python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,tmp);os.replace(tmp,path)
def restore(path, model, optimizer, scheduler, identity):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload['identity']!=identity:raise ValueError('Checkpoint configuration/data identity mismatch')
    model.load_state_dict(payload['model']);optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
    random.setstate(payload['python_rng']);np.random.set_state(payload['numpy_rng']);torch.set_rng_state(payload['torch_rng'])
    if payload['cuda_rng']:torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return int(payload['epoch']),list(payload['history'])
