"""05 — Audit and aggregate measured simulations; no regression/scaling-law fit."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112');D=H.parent/'02_simulation_design/design';O=H.parent/'05_results';O.mkdir(exist_ok=True)
rows=[];burns=pd.read_csv(D/'burnin_combinations.csv');members=pd.read_csv(D/'trajectory_combinations.csv');design=pd.read_csv(D/'trajectory_batches.csv');uids={}
for j in sorted(members.pair_id.unique()):uids[j]=pd.read_parquet(R/'cells'/f'p{j:03d}.parquet').cell_uid.to_numpy()
def check_curve(path):
 c=pd.read_csv(path/'curves.csv');assert len(c)==85 and np.array_equal(c.step,np.arange(85));rho=np.load(path/'per_condition_rho.npy');assert rho.shape==(85,1200) and np.isfinite(rho).all();info=(-.5*np.log1p(-np.clip(rho,0,1-1e-12)**2)).mean(1);np.testing.assert_allclose(info,c.information,atol=1e-12,rtol=1e-10);np.testing.assert_allclose(c.delta_I.iloc[1:],np.diff(info),atol=1e-12);assert np.isfinite(c.loss.iloc[1:]).all();return c,info
for b in sorted((R/'burnins').glob('B*')):
 assert (b/'COMPLETE.json').exists();ref,ri=check_curve(b/'trajectories'/f'{b.name}_pilot_only');ref=ref.set_index('step');burnids=set(burns[burns.burn_id==b.name].pair_id);selected=list((b/'trajectories').glob('*_T*'));assert len(selected)==20
 for t in sorted(selected):
  assert (t/'COMPLETE.json').exists();c,info=check_curve(t);assert c.added_cells.iloc[-1]==8400
  ledger=pd.read_parquet(t/'acquisitions.parquet');wanted=members[members.trajectory_id==t.name];assert len(wanted)==10 and len(ledger)==8400 and ledger.cell_uid.is_unique
  assert set(ledger.pair_id)==set(wanted.pair_id) and not set(ledger.pair_id)&burnids
  counts=ledger.groupby(['step','pair_id']).size();assert len(counts)==840 and counts.eq(10).all() and set(ledger.step)==set(range(1,85))
  for j,g in ledger.groupby('pair_id'):
   assert g.source_sorted_row.is_unique
   assert np.array_equal(uids[j][g.source_sorted_row.to_numpy()],g.cell_uid.to_numpy())
  for k in ['cell_distance','drug_distance','cell_distance_to_pilot','drug_distance_to_pilot']:assert np.isfinite(c[k].iloc[1:]).all()
  c['burn_id']=b.name;c['trajectory_id']=t.name;c['gain_from_baseline']=info-info[0];c['pilot_only_gain']=ri-ri[0];c['excess_gain_vs_pilot_only']=c.gain_from_baseline-c.pilot_only_gain;rows.append(c)
assert len(rows)==240
allrows=pd.concat(rows,ignore_index=True).merge(design[['trajectory_id','group']],on='trajectory_id',validate='many_to_one');assert len(allrows)==20400
allrows.to_csv(O/'measured_curves.csv',index=False);allrows[allrows.step==84].to_csv(O/'endpoints.csv',index=False)
receipt=dict(burnins=12,trajectories=240,pilot_only_references=12,acquisition_steps=20160,acquired_cells_per_trajectory=8400,acquisition_memberships=2016000,post_simulation_fit=False,correlation_reconstruction_passed=True,finite_losses=True,all_cell_uid_ledgers_verified=True,all_batch_memberships_verified=True,no_within_trajectory_duplicates=True,no_acquisition_from_own_burnin=True,source_cell_evaluation_exclusion_receipt=json.loads((R/'CELLS_READY.json').read_text()),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.csv')})
(O/'VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\n');print('VERIFIED:12 burn-ins,240 trajectories,12 controls,20,160steps; no fitted model',flush=True)
