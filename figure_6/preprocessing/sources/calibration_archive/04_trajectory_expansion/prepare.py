"""04A: append 8 random and 2 old-old trajectories per original PRnet burn-in.
Existing trajectories and pilot checkpoints are immutable. No fitted policy.
"""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;B=H.parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112');D=B/'02_simulation_design/design';S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')
burn=pd.read_csv(D/'burnin_combinations.csv');original=pd.read_csv(D/'trajectory_combinations.csv');oo=pd.read_csv(B/'16_old_old_replicate/trajectory_combinations.csv');universe=sorted(burn.pair_id.unique());z=np.load('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1/prepared/panel.npz');li=z['line'];di=z['drug'];held=set(pd.read_parquet(S/'heldout_uids.parquet').cell_uid);tasks=[];members=[];hashes={};poolcache={}
def pool(source,j):
 key=(source,j)
 if key not in poolcache:
  root=R if source=='original' else R/'old_old_replicate';x=np.load(root/'cells'/f'p{j:03d}.npy',mmap_mode='r');u=pd.read_parquet(root/'cells'/f'p{j:03d}.parquet').cell_uid.to_numpy();assert len(x)==len(u) and len(set(u))==len(u) and not(set(u)&held);poolcache[key]=u
 return poolcache[key]
for bid,b in burn.groupby('burn_id'):
 bi=int(bid[1:]);known=set(b.pair_id);knownl=set(li[list(known)]);knownd=set(di[list(known)]);pilot_uids=set().union(*(set(pool('original',int(j))) for j in known));cp=R/'burnins'/bid/'pilot.pt';assert cp.exists();hashes[bid]=hashlib.sha256(cp.read_bytes()).hexdigest()
 existing={tuple(sorted(g.pair_id)) for _,g in original[original.burn_id.eq(bid)].groupby('trajectory_id')};existing|={tuple(sorted(g.pair_id)) for _,g in oo[oo.burn_id.eq(bid)].groupby('trajectory_id')}
 rng=np.random.default_rng(202611150400+bi);eligible=[j for j in universe if j not in known and len(pool('original',j))>=840];assert len(eligible)==108
 rep=[int(j) for j in b.pair_id if (R/'old_old_replicate/cells'/f'p{j:03d}.npy').exists() and len(pool('replicate',int(j)))>=840];assert len(rep)>=20
 repchosen=rng.choice(rep,20,replace=False)
 for k in range(10):
  source='original' if k<8 else 'replicate';group='random' if k<8 else 'old_line_old_drug';tid=bid+('_T'+str(21+k) if k<8 else '_OO'+str(k-5));chosen=None
  for attempt in range(1000):
   candidate=rng.choice(eligible,10,replace=False) if k<8 else repchosen[(k-8)*10:(k-7)*10] if attempt==0 else rng.choice(rep,10,replace=False)
   key=tuple(sorted(map(int,candidate)))
   if key not in existing:chosen=key;existing.add(key);break
  assert chosen is not None
  task_id=len(tasks);tasks.append(dict(task_id=task_id,burn_id=bid,trajectory_id=tid,group=group,source=source))
  alluids=[]
  for rank,j in enumerate(chosen):
   u=pool(source,j);seed=20261115000000+bi*10000+k*100+rank;ix=np.random.default_rng(seed).permutation(len(u))[:840];selected=u[ix];assert not(set(selected)&pilot_uids);alluids.extend(selected)
   actual=('old_line' if li[j] in knownl else 'new_line')+'_'+('old_drug' if di[j] in knownd else 'new_drug')
   if k>=8:assert actual=='old_line_old_drug'
   members.append(dict(task_id=task_id,burn_id=bid,trajectory_id=tid,assigned_group=group,actual_group=actual,pair_id=j,cell_order_seed=seed,available_cells=len(u),source=source,cells_per_step=10))
  assert len(alluids)==8400 and len(set(alluids))==8400
pd.DataFrame(tasks).to_csv(H/'tasks.csv',index=False);pd.DataFrame(members).to_csv(H/'trajectory_combinations.csv',index=False)
manifest=dict(existing_trajectories=264,additional_trajectories=120,expected_total=384,burnins=12,per_burn_final={'new_line_new_drug':4,'new_line_old_drug':4,'old_line_new_drug':4,'old_line_old_drug':4,'random':16},steps=84,targets_per_trajectory=10,cells_per_target_step=10,added_cells_per_trajectory=8400,random_pool='108 original non-burnin combinations',oldold_pool='Existing normalized plate14 replicate arrays, eligible >=840cells',reuse='Combinations and cells may recur across trajectories, as in original design; no repeated cells within a trajectory; all new whole batches distinct from existing batches within burn-in',oldold_note='Four ten-combination batches cannot all be pair-disjoint within a36-combination burn-in; cross-trajectory overlap is permitted',pilot_sha256=hashes,heldout_overlap=0,burnin_cell_overlap=0,training='Resume each independent trajectory from original pilot checkpoint; same84x110updates,CPUmodel,loss,optimizer,RNGrestore,evaluation and normalization',post_simulation_fit=False)
(H/'DESIGN.json').write_text(json.dumps(manifest,indent=2));print(json.dumps({k:v for k,v in manifest.items() if k!='pilot_sha256'},indent=2))
