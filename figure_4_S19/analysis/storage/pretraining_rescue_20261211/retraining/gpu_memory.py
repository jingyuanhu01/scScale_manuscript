import json, os
import torch
def report(step):
    if not torch.cuda.is_available(): return
    device=torch.cuda.current_device()
    props=torch.cuda.get_device_properties(device)
    print('GPU_MEMORY '+json.dumps(dict(job_id=os.environ.get('SLURM_JOB_ID'),step=int(step),device=props.name,total_GiB=props.total_memory/2**30,allocated_GiB=torch.cuda.memory_allocated(device)/2**30,reserved_GiB=torch.cuda.memory_reserved(device)/2**30,peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved(device)/2**30)),flush=True)
