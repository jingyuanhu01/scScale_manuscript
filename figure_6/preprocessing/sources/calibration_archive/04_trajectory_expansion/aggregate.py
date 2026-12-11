"""04C: audit all384 trajectories and publish only measured PRnet results."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;B=H.parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112');O=B/'05_results/expanded384';O.mkdir(exist_ok=True);D=B/'02_simulation_design/design'
old=pd.read_csv(D/'trajectory_combinations.csv');oo=pd.read_csv(B/'16_old_old_replicate/trajectory_combinations.csv');new=pd.read_csv(H/'trajectory_combinations.csv');alltasks=[]
for tid,g in old.groupby('trajectory_id'):alltasks.append((tid,g.burn_id.iloc[0],g.assigned_group.iloc[0],R/'burnins'/g.burn_id.iloc[0]/'trajectories'/tid,R,g))
for tid,g in oo.groupby('trajectory_id'):alltasks.append((tid,g.burn_id.iloc[0],'old_line_old_drug',R/'old_old_replicate/burnins'/g.burn_id.iloc[0]/'trajectories'/tid,R/'old_old_replicate',g))
for tid,g in new.groupby('trajectory_id'):alltasks.append((tid,g.burn_id.iloc[0],g.assigned_group.iloc[0],R/'trajectory_expansion/burnins'/g.burn_id.iloc[0]/'trajectories'/tid,R if g.source.iloc[0]=='original' else R/'old_old_replicate',g))
assert len(alltasks)==384 and len(set(t[0] for t in alltasks))==384
uids={};rows=[];refs={}
for tid,bid,group,dest,source,members in alltasks:
 assert (dest/'COMPLETE.json').exists(),tid
 c=pd.read_csv(dest/'curves.csv');assert np.array_equal(c.step,np.arange(85)) and c.added_cells.iloc[-1]==8400;rho=np.load(dest/'per_condition_rho.npy');assert rho.shape==(85,1200) and np.isfinite(rho).all();info=(-.5*np.log1p(-np.clip(rho,0,1-1e-12)**2)).mean(1);np.testing.assert_allclose(info,c.information,rtol=1e-10,atol=1e-12);np.testing.assert_allclose(np.diff(info),c.delta_I.iloc[1:],rtol=1e-10,atol=1e-12);assert np.isfinite(c.loss.iloc[1:]).all()
 ledger=pd.read_parquet(dest/'acquisitions.parquet');assert len(ledger)==8400 and ledger.cell_uid.is_unique and set(ledger.pair_id)==set(members.pair_id);cnt=ledger.groupby(['step','pair_id']).size();assert len(cnt)==840 and cnt.eq(10).all()
 for p,g in ledger.groupby('pair_id'):
  key=(str(source),p)
  if key not in uids:uids[key]=pd.read_parquet(source/'cells'/f'p{p:03d}.parquet').cell_uid.to_numpy()
  seed=int(members[members.pair_id.eq(p)].cell_order_seed.iloc[0]);expected=np.random.default_rng(seed).permutation(len(uids[key]))[:840];assert np.array_equal(g.source_sorted_row.to_numpy(),expected);assert np.array_equal(uids[key][expected],g.cell_uid.to_numpy())
 if bid not in refs:refs[bid]=pd.read_csv(R/'burnins'/bid/'trajectories'/(bid+'_pilot_only')/'curves.csv').information.to_numpy()
 ri=refs[bid];np.testing.assert_allclose(info[0],ri[0],atol=1e-12);c['burn_id']=bid;c['trajectory_id']=tid;c['group']=group;c['gain_from_baseline']=info-info[0];c['pilot_only_gain']=ri-ri[0];c['excess_gain_vs_pilot_only']=c.gain_from_baseline-c.pilot_only_gain;c['source_pool']='plate14_replicate' if group=='old_line_old_drug' else 'original';rows.append(c)
d=pd.concat(rows,ignore_index=True);assert len(d)==32640;counts=d[d.step.eq(84)].groupby(['burn_id','group']).size().unstack();expected={'old_line_old_drug':4,'old_line_new_drug':4,'new_line_old_drug':4,'new_line_new_drug':4,'random':16}
for g,n in expected.items():assert counts[g].eq(n).all()
d.to_csv(O/'measured_curves.csv',index=False);d[d.step.eq(84)].to_csv(O/'endpoints.csv',index=False);counts.to_csv(O/'trajectory_counts.csv');d.groupby(['burn_id','group','added_cells']).gain_from_baseline.mean().reset_index().to_csv(O/'group_mean_curves.csv',index=False)
a=dict(burnins=12,trajectories=384,pilot_only_references=12,steps=84,per_burn=expected,losses_finite=True,per_condition_information_reconstructed=True,cell_ledgers_and_seeds_verified=True,pilot_baselines_matched=True,no_parameter_fit=True,source_design=str(H/'DESIGN.json'),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.csv')});(O/'VERIFIED.json').write_text(json.dumps(a,indent=2));(H/'COMPLETE.json').write_text(json.dumps(a,indent=2));print('VERIFIED384',flush=True)
