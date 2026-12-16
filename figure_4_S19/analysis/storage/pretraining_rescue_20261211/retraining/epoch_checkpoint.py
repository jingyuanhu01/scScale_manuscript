"""Atomic epoch-boundary checkpoints with complete optimizer and RNG state."""
import os, random, math
from pathlib import Path
import numpy as np
import torch
def check_finite(value):
    if torch.is_tensor(value):
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise FloatingPointError('Nonfinite checkpoint tensor')
    elif isinstance(value, dict):
        for item in value.values(): check_finite(item)
    elif isinstance(value, (tuple, list)):
        for item in value: check_finite(item)
    elif isinstance(value, (float, np.floating)) and not math.isfinite(value):
        raise FloatingPointError('Nonfinite checkpoint scalar')
def validate(payload):
    for key in ('model','optimizer','scheduler','progress','history'): check_finite(payload.get(key))

def save(path, model, optimizer, scheduler, epoch, history, identity, progress=None):
    payload=dict(progress=progress,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,history=history,identity=identity,
                 python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    validate(payload)
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,tmp)
    if path.exists():
        previous=path.with_name('checkpoint_previous.pt')
        backup=previous.with_suffix('.pt.tmp')
        if backup.exists(): backup.unlink()
        os.link(path,backup);os.replace(backup,previous)
    os.replace(tmp,path)
def restore(path, model, optimizer, scheduler, identity):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    validate(payload)
    if payload['identity']!=identity:
        old=dict(payload['identity'])
        allowed=(os.environ.get('ALLOW_CPU_TO_CUDA')=='1' and old.get('device_backend')=='cpu' and identity.get('device_backend')=='cuda')
        old['device_backend']='cuda';old['deterministic_algorithms']=True
        if not allowed or old!=identity:raise ValueError('Checkpoint configuration/data identity mismatch')
        print('CPU_TO_CUDA_RESUME: preserving model/optimizer/scheduler/CPU RNG/batch position; CUDA RNG initialized from model seed',flush=True)
    model.load_state_dict(payload['model']);optimizer.load_state_dict(payload['optimizer']);scheduler.load_state_dict(payload['scheduler'])
    random.setstate(payload['python_rng']);np.random.set_state(payload['numpy_rng']);torch.set_rng_state(payload['torch_rng'])
    if payload['cuda_rng']:torch.cuda.set_rng_state_all(payload['cuda_rng'])
    return int(payload['epoch']),list(payload['history'])
