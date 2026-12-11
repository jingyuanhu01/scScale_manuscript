"""Freeze a local, unmodified JY3 runtime and reusable results; no GPU submission."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
LIVE=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_random_calibration_20261030_v2/08_benchmark_count_distance_indicator')
HANDOFF=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/state_sijia_handoff_20261101')
RUN=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_adoption_20261102_v1')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    for name in ['logs','tasks','numba']:(RUN/name).mkdir(exist_ok=True)
    link=HERE/'runtime'
    if not link.exists():link.symlink_to(RUN,target_is_directory=True)
    assert link.resolve()==RUN
    source=HERE/'source';source.mkdir(exist_ok=True)
    hashes={}
    for name in ['core.py','state_common.py','common.py','policies.py','metrics.py','architecture.json','PROTOCOL.json','PARAMETERS.json']:
        original=HANDOFF/'source/benchmark'/name
        assert sha(original)==sha(LIVE/name),name
        target=source/name
        if target.exists():assert sha(target)==sha(original)
        else:shutil.copy2(original,target)
        hashes[str(target)]=sha(target)
    for name in ['conditions.csv','groups.csv','genes.csv']:
        target=source/name
        if target.exists():assert sha(target)==sha(LIVE/name)
        else:shutil.copy2(LIVE/name,target)
        hashes[str(target)]=sha(target)
    for name in ['chemical.npy','controls_SE.npy','controls_expression.npy','test.npy','reference.npz','normalized','heldout_uids.parquet']:
        target=source/name
        if not target.exists():target.symlink_to(LIVE/name,target_is_directory=(LIVE/name).is_dir())
        assert target.resolve()==(LIVE/name).resolve()
    table=pd.read_csv(source/'conditions.csv')
    selected=table[table.eligible.eq(True)]
    assert len(selected)==200 and selected.pilot.sum()==72
    groups=pd.read_csv(source/'groups.csv').set_index('pair_id')
    held=pq.read_table(source/'heldout_uids.parquet',columns=['cell_uid']).column(0).to_pylist()
    assert len(held)==len(set(held))==50000
    held=set(held);alltrain=set();calibration=set();array_manifest=[]
    for row in selected.itertuples():
        gid=int(row.pair_id);arr=source/'normalized'/f'p{gid:03d}.npy'
        order=LIVE/'orders'/f'p{gid:03d}.parquet'
        cells=pd.read_parquet(order);train=cells[cells.role.eq('training')]
        val=cells[cells.role.eq('calibration_validation')]
        names=set(train.cell_uid);vnames=set(val.cell_uid)
        assert len(names)==len(train) and names.isdisjoint(held) and names.isdisjoint(alltrain)
        assert names.isdisjoint(vnames) and vnames.isdisjoint(held)
        alltrain.update(names);calibration.update(vnames)
        y=np.load(arr,mmap_mode='r')
        assert y.shape==(int(groups.loc[gid,'training_cells']),1977) and y.dtype==np.float32
        assert len(train)==len(y) and np.array_equal(train.array_row.to_numpy(),np.arange(len(y)))
        assert len(y)-(250 if row.pilot else 0)>=250
        array_manifest.append(dict(group_id=gid,training_cells=len(y),path=str(arr.resolve()),bytes=arr.stat().st_size,mtime_ns=arr.stat().st_mtime_ns,order_sha256=sha(order)))
    assert len(alltrain)==441976 and alltrain.isdisjoint(calibration)
    data=dict(status='PASS_EXACT_JY3_DATA_SCHEMA_AND_UID_BOUNDARIES',conditions=200,pilot_conditions=72,
        training_UIDs=len(alltrain),benchmark_heldout_UIDs=len(held),calibration_UIDs=len(calibration),
        train_and_benchmark_UIDs_disjoint=True,calibration_excluded=True,arrays=array_manifest)
    (HERE/'DATA_VERIFIED.json').write_text(json.dumps(data,indent=2)+'\n')
    checkpoints=[];completed=[]
    for seed in [0,1,2]:
        pilot=LIVE/'pilots'/f'seed_{seed}'
        receipt=json.loads((pilot/'COMPLETE.json').read_text())
        assert receipt['converged'] and receipt['cells']==18000
        checkpoints.append(pilot/'best.pt')
        for method in ['information','random','naive','iterpert']:
            folder=LIVE/'runs'/f'seed_{seed}_{method}'
            done=json.loads((folder/'COMPLETE.json').read_text())
            assert done['steps']==1000 and done['evaluations']==201 and done['pilot_sha256']==receipt['checkpoint_sha256']
            assert len(list(folder.glob('evaluation_*.npz')))==201
            completed.append(dict(done,source=str(folder)))
            checkpoints.append(folder/'checkpoint_0320.pt')
        for step in [0,1,2]:checkpoints.append(LIVE/'runs'/f'seed_{seed}_information'/f'checkpoint_{step:04d}.pt')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path,digest in zip(checkpoints,pool.map(sha,checkpoints)):hashes[str(path)]=digest
    for seed in [0,1,2]:
        receipt=json.loads((LIVE/'pilots'/f'seed_{seed}'/'COMPLETE.json').read_text())
        assert hashes[str(LIVE/'pilots'/f'seed_{seed}'/'best.pt')]==receipt['checkpoint_sha256']
    for name in ['chemical.npy','controls_SE.npy','controls_expression.npy','reference.npz']:
        hashes[str(source/name)]=sha(source/name)
    protocol=dict(method_id='jy3-exact-small-state-reuse-20261102-v1',
        authorization='User: 开始进行吧; exact JY3 adoption, existing-result reuse, bounded parity checks and expansion preparation',
        cumulative_GPU_hour_cap=260,source_run=str(LIVE),source_handoff=str(HANDOFF),source_runtime=str(source),runtime=str(RUN),
        seeds=[0,1,2],methods=['information','random','naive','iterpert'],
        source_panel_ids=json.loads((source/'PROTOCOL.json').read_text())['ids'],
        small_model=dict(layers=4,width=256,heads=8,direct_gene_output=1977,dropout=0,expression_energy_only=True),
        fixed_panel=dict(drugs=20,lines=10,conditions=200,pilot_pairs=72,pilot_cells=18000,heldout_cells_per_pair=250),
        online_cycle=dict(batch=250,adapt_updates=10,replay_updates=100,adapt_lr=1e-5,replay_lr_max=1e-5,replay_lr_min=1e-6),
        existing_trajectories_reused=12,existing_added_cells_per_trajectory=250000,
        parity_scope=dict(recompute_initial_and_all_four_method_step320_predictions=True,match_first_two_source_training_cycles=True,
            own_resume_between_cycles_bitwise=True,CUDA_training_updates_per_seed=330,maximum_probe_GPU_wall_minutes=15),
        tolerances=dict(prediction_max_abs=0.002,mean_information_abs=0.00001,response_RMSE_abs=0.00001,
            source_model_tensor_max_abs=0.00001,source_Adam_tensor_max_abs=0.00001,own_resume_requires_bitwise=True),
        evaluation='Original fixed 250 held-out cells per all 200 conditions; no pooled training targets or condition selection',
        original_results_preserved=True,expansion='Prepare a nested 20x20 metadata/UID plan and timing estimate after parity gates; no unspecified full-panel retraining',
        source_sha256=hashes,worker_sha256=sha(HERE/'worker.py'),prepared_UTC=datetime.now(timezone.utc).isoformat())
    (HERE/'PROTOCOL.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (HERE/'REUSED_TRAJECTORIES.json').write_text(json.dumps(completed,indent=2)+'\n')
    audit=WORK/'tahoe_JY3_audit_20261102_v1'
    results=HERE/'results';results.mkdir(exist_ok=True)
    for name in ['TEAM_ALL_THREE_SEEDS_FULL_CURVES.csv','TEAM_RESULTS_BY_SEED_AND_BUDGET.csv','TEAM_THREE_SEED_MEANS.csv','TEAM_FULL_THREE_SEEDS.png','TEAM_FULL_THREE_SEEDS.pdf','FIGURE_CAPTION.txt']:
        shutil.copy2(audit/name,results/name)
    verified=dict(status='PASS_PREPARED_FOR_THREE_SEED_GPU_PARITY',protocol_sha256=sha(HERE/'PROTOCOL.json'),
        source_files_unchanged=True,completed_trajectories_reused=12,source_checkpoint_hashes=len(checkpoints),
        approved_GPU_cap_hours=260,GPU_jobs_submitted=0)
    (HERE/'CPU_READY.json').write_text(json.dumps(verified,indent=2)+'\n')
    print(json.dumps(verified),flush=True)


if __name__=='__main__':main()
