from pathlib import Path
import sys,os,json,time,copy,hashlib,fcntl,shutil
import numpy as np,pandas as pd,torch
from runtime import H,R,CFG,atomic_save,atomic_json,equal
from runtime_baselines import Runtime
from metrics_restart import Evaluator
seed=int(os.environ.get('RESTART_SEED','0'));model=sys.argv[1];method=sys.argv[2];smoke='--smoke' in sys.argv
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','16')));torch.set_num_interop_threads(1)
out=R/(('smoke_'+os.environ.get('RESTART_DEVICE','cpu')) if smoke else 'runs')/f'seed_{seed}'/(model+'_'+method);out.mkdir(parents=True,exist_ok=True);lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
permanent=H/'permanent'/f'seed_{seed}'/(model+'_'+method);permanent.mkdir(parents=True,exist_ok=True)
assert json.loads((H/'MENU_READY.json').read_text())['passed'];assert json.loads((H/'REFERENCES_READY.json').read_text())['passed'];assert json.loads((H/'METRIC_REFERENCE_READY.json').read_text())['passed']
if (out/'COMPLETE.json').exists():print('ALREADY COMPLETE',flush=True);sys.exit(0)
rt=Runtime(model,'identity-heldout')
if os.environ.get('RESTART_DEVICE')=='cuda':
 from gpu_adapter import enable
 enable(rt)
rt.initialize_menu();ev=Evaluator(rt);print('LOADED',model,method,seed,flush=True)
split=json.loads((H/'SPLIT_MANIFEST.json').read_text());forbid=~rt.table.identity_training_allowed.to_numpy();updates=0;roundno=0;curves=[];batches=[];training=[]
def exposure():
 treated=set(rt.table.loc[rt.counts>0,'cell_name']);drugs=set(rt.table.loc[rt.counts>0,'drug']);controls=set(split['pilot_PRnet_control_lines'] if model=='PRnet' else split['pilot_STATE_control_input_training_lines'])|treated
 assert not controls&set(split['heldout_lines']);assert not drugs&set(split['excluded_drug_aliases']);assert not rt.counts[forbid].any()
 return {'treated_seen_lines':sorted(treated),'control_exposed_lines':sorted(controls),'seen_lines':sorted(treated|controls),'seen_drugs':sorted(drugs),'heldout_lines_still_unseen':split['heldout_lines'],'heldout_drugs_still_unseen':split['heldout_drugs']}
def state():return {'state':rt.snapshot(),'used_actions':sorted(rt.used_actions),'updates':updates,'round':roundno,'curves':curves,'batches':batches,'training':training,'seed':seed,'model':model,'method':method,'plan_sha256':CFG['plan_sha256'],'device':os.environ.get('RESTART_DEVICE','cpu'),'exposure':exposure()}
def evaluate(budget,archive=False):
 cell_path=R/'per_cell_predictions'/f'seed_{seed}'/(model+'_'+method)/f'cells_{budget:06d}.npy' if archive else None
 rows,p=ev.compute(rt,out,budget,cell_path);curves.extend(rows)
 if archive:
  ck=permanent/f'checkpoint_{budget:06d}.pt';atomic_save(ck,state());shutil.copy2(p,permanent/p.name);atomic_json(permanent/f'receipt_{budget:06d}.json',{'added_cells':budget,'checkpoint_bytes':ck.stat().st_size,'checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'means_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'per_cell_path':str(cell_path),'exposure':exposure()})
 return rows
# Metadata/time gates deliberately run before any optimization.
if smoke:
 initial=rt.snapshot();assert rt.n0==153338
 bad=int(np.flatnonzero(forbid)[0])
 try:rt.add(bad,{'pair_id':bad,'pool_start':0,'cells':250});raise RuntimeError('forbidden acquisition accepted')
 except AssertionError:pass
 # Common prefix admission/sampler and full-state exact resume.
 torch.manual_seed(2026112201);rt.gen.manual_seed(2026112202);rt.rng=np.random.default_rng(2026112203)
 e=CFG['common_prefix'][0];start=rt.n;rt.add(e['pair_id'],{'pair_id':e['pair_id'],'pool_start':0,'cells':e['cells'],'batch_id':'common_prefix'});new=np.arange(start,rt.n);rt.reset_new_batch(new)
 loss=rt.train_step(new);snap=rt.snapshot();loss1=rt.train_step(new);expected=rt.snapshot();atomic_save(out/'resume.pt',snap);rt.restore(torch.load(out/'resume.pt',map_location='cpu',weights_only=False));rt.predict(rt.ids[:16]);loss2=rt.train_step(new);equal(expected,rt.snapshot());assert loss1==loss2
 # Full per-cell inference and permanent-save contract, using diagnostic copies only.
 rows,p=ev.compute(rt,out,250,out/'diagnostic_per_cell.npy');assert np.load(out/'diagnostic_per_cell.npy',mmap_mode='r').shape==(4136,128,1977)
 atomic_save(out/'diagnostic_checkpoint.pt',state());assert np.load(p)['prediction'].shape==(4136,1977)
 atomic_json(H/f'SMOKE_{model}_{os.environ.get("RESTART_DEVICE","cpu")}.json',{'passed':True,'exact_nonempty_optimizer_resume':True,'forbidden_identity_rejected':True,'controls_excluded':True,'all_pair_predictions_finite':True,'per_cell_save_verified':True,'loss':loss,'job':os.environ.get('SLURM_JOB_ID')});print('SMOKE PASSED',model,flush=True);sys.exit(0)
assert json.loads((H/'LAUNCH_GATE.json').read_text())['passed']
last=out/'latest.pt'
if not last.exists():evaluate(0,archive=True)
# Rebuild the identical common prefix for all24tasks, then restore if continuing.
torch.manual_seed(2026112201);rt.gen.manual_seed(2026112202);rt.rng=np.random.default_rng(2026112203)
for z,e in enumerate(CFG['common_prefix']):
 start=rt.n;j=e['pair_id'];rt.add(j,{'pair_id':j,'pool_start':int(rt.taken[j]),'cells':e['cells'],'batch_id':'common_prefix_'+str(z)});new=np.arange(start,rt.n);rt.reset_new_batch(new)
 for k in range(e['cells']*80//1000):loss=rt.train_step(new);updates+=1
assert rt.n-rt.n0==4000 and updates==320;exposure()
# Frozen ITERPERT uses this post-prefix representation for every subsequent round.
pred=rt.predict(rt.ids);response=pred-rt.cm[rt.ln[rt.ids]];features=np.concatenate([rt.static_cell,rt.static_drug,rt.normalize(response)],axis=1)/np.sqrt(3);rt.fixed_features=torch.from_numpy(features.astype(np.float32));rt.fixed_kernel_sha256=hashlib.sha256(rt.fixed_features.numpy().tobytes()).hexdigest()
torch.manual_seed(2026112200+10*seed+1);rt.gen.manual_seed(2026112200+10*seed+2);rt.rng=np.random.default_rng(2026112200+10*seed+3);rt.sel_rng=np.random.default_rng(seed)
if last.exists():
 ck=torch.load(last,map_location='cpu',weights_only=False);assert ck['plan_sha256']==CFG['plan_sha256'];rt.restore(ck['state']);rt.used_actions=set(ck['used_actions']);updates=ck['updates'];roundno=ck['round'];curves=ck['curves'];batches=ck['batches'];training=ck['training']
else:evaluate(4000);atomic_save(last,state())
started=time.time();milestones=[100000,200000,300000,400000,500000]
while rt.n-rt.n0<500000:
 before=rt.n-rt.n0;t=time.time();j,score=rt.select_bundle(method);selection_seconds=time.time()-t;cost=int(rt.cost[j]);cross=[b for b in milestones if before<b<=before+cost]
 if cross and before+cost!=cross[0] and not (permanent/f'receipt_{before:06d}.json').exists():evaluate(before,archive=True)
 roundno+=1;start=rt.n;rt.acquire_bundle(j);new=np.arange(start,rt.n);rt.reset_new_batch(new);losses=[];t=time.time()
 for k in range(cost*80//1000):
  loss=rt.train_step(new);assert np.isfinite(loss);losses.append(loss);updates+=1
  if k%80==0:atomic_json(out/'PROGRESS.json',{'state':'training','seed':seed,'model':model,'method':method,'added_cells':rt.n-rt.n0,'updates':updates,'loss':loss,'time':time.time(),'job':os.environ.get('SLURM_JOB_ID')})
 assert rt.new_batch.exposure.min()>=10;exposure();budget=rt.n-rt.n0
 training.append({'round':roundno,'added_cells':budget,'updates':updates,'loss':float(np.mean(losses)),'training_seconds':time.time()-t,'selection_seconds':selection_seconds,'minimum_new_cell_exposure':int(rt.new_batch.exposure.min())});batches.append({'round':roundno,'batch_id':rt.catalog.batch_id.iloc[j],'added_cells':budget,'cost':cost,'score':score});evaluate(budget,archive=bool(cross));atomic_save(last,state())
 pd.DataFrame(curves).drop_duplicates(['added_cells','group'],keep='last').to_csv(out/'curves.csv',index=False);pd.DataFrame(training).to_csv(out/'training.csv',index=False);pd.DataFrame(rt.events).to_csv(out/'acquisitions.csv',index=False);pd.DataFrame(batches).to_csv(out/'batches.csv',index=False)
 print('ROUND',roundno,'CELLS',budget,'UPDATES',updates,'LOSS',training[-1]['loss'],flush=True)
assert updates==40000 and rt.taken.sum()==500000 and np.all(rt.taken<=rt.available);exposure()
for name in ['curves.csv','training.csv','acquisitions.csv','batches.csv']:shutil.copy2(out/name,permanent/name)
atomic_json(out/'COMPLETE.json',{'passed':True,'model':model,'method':method,'seed':seed,'added_cells':500000,'updates':updates,'rounds':roundno,'seconds':time.time()-started,'exposure':exposure()});shutil.copy2(out/'COMPLETE.json',permanent/'COMPLETE.json');print('COMPLETE',flush=True)
