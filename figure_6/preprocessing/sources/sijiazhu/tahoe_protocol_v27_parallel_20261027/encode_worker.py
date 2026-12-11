"""One GPU consumes disjoint paid-pilot chunks, with per-chunk resume."""
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from common import ROOT, save, sha, verify
from budget import authorize_active_job

STOP = False


def stop(*_):
    global STOP
    STOP = True


def main():
    protocol = verify()
    job = os.environ['SLURM_JOB_ID']
    reservation = authorize_active_job(job)
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert props.total_memory >= 18 * 1024**3
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True)
    signal.signal(signal.SIGUSR1,stop);signal.signal(signal.SIGTERM,stop)
    task=os.environ.get('SLURM_PROCID','0')
    status_path=ROOT/'encoded'/f'WORKER_{job}_{task}.json'
    started=time.monotonic()
    # No process is allowed to extend its reserved Slurm allocation.
    deadline=int(os.environ.get('SLURM_JOB_END_TIME',time.time()+reservation['reserve_seconds']/reservation['gpus']))-120
    receipt=json.loads((ROOT/'RAW_READY.json').read_text())
    parts=receipt['parts']
    order=np.random.default_rng(int(job)+int(task)).permutation(len(parts))
    from se_encoder import load,encode_rows
    model,collator,_=load()
    completed=[];cells=0
    for i in order:
        if STOP or time.time()>=deadline:break
        name=parts[int(i)];rawdir=ROOT/'raw'/name;out=ROOT/'encoded'/name
        if (out/'COMPLETE.json').exists():continue
        claim=ROOT/'claims'/name
        try:claim.mkdir()
        except FileExistsError:continue
        save(claim/'OWNER.json',dict(job=job,task=task))
        try:
            if (out/'COMPLETE.json').exists():continue
            out.mkdir(exist_ok=True)
            r=json.loads((rawdir/'COMPLETE.json').read_text())
            assert sha(rawdir/'COUNTS.npz')==r['raw_sha256']
            assert sha(rawdir/'UIDS.parquet')==r['UID_sha256']
            meta=pd.read_parquet(rawdir/'UIDS.parquet')
            raw=sparse.load_npz(rawdir/'COUNTS.npz')
            partial=out/'PROGRESS.json';embedding=out/'CELL_EMBEDDINGS.npy';cursor=0
            if partial.exists():
                previous=json.loads(partial.read_text())
                assert previous['raw_sha256']==r['raw_sha256']
                cursor=previous['encoded_cells']
            z=np.lib.format.open_memmap(embedding,mode='r+' if cursor else 'w+',dtype='float32',shape=(len(meta),2048))
            for start in range(cursor,len(meta),256):
                if STOP or time.time()>=deadline:break
                end=min(start+256,len(meta))
                z[start:end]=encode_rows(model,collator,raw[start:end],meta.cell_uid.iloc[start:end].tolist())
                z.flush();cursor=end
                save(partial,dict(encoded_cells=cursor,total_cells=len(meta),raw_sha256=r['raw_sha256'],
                    job_id=job,GPU=props.name,hardware_specific_resume=True))
                save(status_path,dict(status='RUNNING',stage='SE_encode',job_id=job,GPU=props.name,
                    completed_chunks=len(completed),completed_cells=cells,current_chunk=name,
                    current_chunk_cells=cursor,elapsed_seconds=time.monotonic()-started))
            del z,raw
            if cursor<len(meta):break
            save(out/'COMPLETE.json',dict(status='PASS_FROZEN_SE_PILOT_CHUNK',cells=len(meta),
                UID_sha256=r['UID_sha256'],embedding_sha256=sha(embedding),raw_sha256=r['raw_sha256'],
                job_id=job,GPU=props.name,hardware_class='MIG' if 'MIG' in props.name else 'FULL_GPU',
                protocol_sha256=sha(ROOT/'PROTOCOL.json'),formal_test_expression_read=False,
                unacquired_expression_read=False))
            completed.append(name);cells+=len(meta)
            print('ENCODED_CHUNK',name,len(meta),flush=True)
        finally:
            (claim/'OWNER.json').unlink(missing_ok=True)
            claim.rmdir()
    save(status_path,dict(status='STOPPED_AT_BUDGET_OR_SIGNAL' if STOP or time.time()>=deadline else 'QUEUE_VISITED',
        job_id=job,GPU=props.name,completed_chunks=completed,completed_cells=cells,
        elapsed_seconds=time.monotonic()-started,all_chunks_complete=all((ROOT/'encoded'/name/'COMPLETE.json').exists() for name in parts)))
    print('WORKER_FINISHED',job,task,cells,flush=True)


if __name__=='__main__':main()
