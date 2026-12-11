# Reuse exactly the existing data/model/step/probe definitions, not its fixed-schedule driver.
from pathlib import Path
src=Path(__file__).with_name('train.py').read_text()
exec(compile(src.split("print('LOADED',name")[0],str(Path(__file__).with_name('train.py')),'exec'),globals())
original=O;O=original/'convergence';O.mkdir(exist_ok=True);torch.set_num_threads(16);threads=16
rule=json.loads((H/'STOPPING_RULE.json').read_text());rule_hash=hashlib.sha256((H/'STOPPING_RULE.json').read_bytes()).hexdigest()
source=original/'pilot.pt';source_hash=hashlib.sha256(source.read_bytes()).hexdigest();initial=torch.load(source,weights_only=False)
assert initial['epochs']==40 and initial['training_cells']==153338
restore(initial)
# Verify exact continuation from the trained model, including nonempty Adam and all RNGs.
before=snapshot();batch=plan()[0];loss1=step(batch,41);expected=snapshot();restore(before);probe();ckpt(O/'resume_gate.pt',snapshot());restore(torch.load(O/'resume_gate.pt',weights_only=False));batch2=plan()[0];loss2=step(batch2,41);same(expected,snapshot());assert loss1==loss2;restore(before)
save(O/'RESUME_VERIFIED.json',dict(source=str(source),source_sha256=source_hash,exact_model_optimizer_rng_resume=True,probe_preserves_rng=True,loss=loss2,job=os.environ.get('SLURM_JOB_ID'),time=time.time()))
history=initial['history'];updates=initial['updates'];epoch=41;position=0;current_plan=None;losses=[];checks=[];streak=0
if (O/'latest.pt').exists():
 s=torch.load(O/'latest.pt',weights_only=False);assert s['rule_sha256']==rule_hash;restore(s);history=s['history'];updates=s['updates'];epoch=s['epoch'];position=s['position'];current_plan=s['plan'];losses=s['epoch_losses'];checks=s['checks'];streak=s['streak']
def stopping_check(hist,epoch):
 if epoch<60 or epoch%10:return None
 prior=hist[-20:-10];recent=hist[-10:];rec={'epoch':epoch}
 for key,limit in [('loss',.005),('training_rmse',.01)]:
  a=float(np.mean([r[key] for r in prior]));b=float(np.mean([r[key] for r in recent]));delta=abs(b-a)/max(abs(a),1e-12)
  rec[key]={'prior10':a,'recent10':b,'relative_absolute_change':delta,'threshold':limit,'passed':delta<limit}
 rec['passed']=rec['loss']['passed'] and rec['training_rmse']['passed'];return rec
start=time.monotonic();converged=False
print('RESUMED',name,epoch,updates,flush=True)
for e in range(epoch,1001):
 if current_plan is None:current_plan=plan();position=0;losses=[]
 for k in range(position,len(current_plan)):
  value=step(current_plan[k],e);assert np.isfinite(value);losses.append(value);updates+=1
  if updates%100==0:
   save(O/'PROGRESS.json',dict(state='training',epoch=e,epoch_update=k+1,epoch_updates=len(current_plan),updates=updates,loss=value,plateau_streak=streak,time=time.time(),job=os.environ.get('SLURM_JOB_ID')))
  if updates%500==0:
   ckpt(O/'latest.pt',snapshot(epoch=e,position=k+1,plan=current_plan,epoch_losses=losses,updates=updates,history=history,checks=checks,streak=streak,rule_sha256=rule_hash));print('TRAIN',name,e,updates,value,flush=True)
 rmse=probe();rec=dict(epoch=e,updates=updates,loss=float(np.mean(losses)),training_rmse=rmse,elapsed_seconds=time.monotonic()-start);history.append(rec);pd.DataFrame(history).to_csv(O/'training.csv',index=False)
 check=stopping_check(history,e)
 if check is not None:
  streak=streak+1 if check['passed'] else 0;check['consecutive_passes']=streak;checks.append(check);save(O/'STOPPING_CHECKS.json',checks);print('PLATEAU_CHECK',name,json.dumps(check),flush=True)
 ckpt(O/'latest.pt',snapshot(epoch=e+1,position=0,plan=None,epoch_losses=[],updates=updates,history=history,checks=checks,streak=streak,rule_sha256=rule_hash))
 save(O/'PROGRESS.json',dict(state='training',**rec,plateau_streak=streak,time=time.time(),job=os.environ.get('SLURM_JOB_ID')));print('EPOCH',name,e,rec['loss'],rmse,flush=True);current_plan=None;position=0
 if streak>=2:converged=True;break
if not converged:
 save(O/'REVIEW_REQUIRED.json',dict(reason='Safety epoch limit reached without convergence',epoch=e,checks=checks[-2:]));raise RuntimeError('Safety limit is not convergence')
for p in model.state_dict().values():assert torch.isfinite(p).all()
ckpt(O/'pilot.pt',snapshot(epochs=e,updates=updates,history=history,training_cells=len(d.x),split_sha256=initial['split_sha256'],model_name=name,rule_sha256=rule_hash,stopping_checks=checks))
save(O/'COMPLETE.json',dict(status='converged_under_training_plateau_rule',epochs=e,updates=updates,training_cells=len(d.x),final_training_rmse=rmse,training_loss=rec['loss'],checkpoint_sha256=hashlib.sha256((O/'pilot.pt').read_bytes()).hexdigest(),rule_sha256=rule_hash,final_checks=checks[-2:],source_checkpoint_sha256=source_hash,test_responses_used=False,acquisition_run=False,threads=threads,time=time.time(),job=os.environ.get('SLURM_JOB_ID')))
save(O/'PROGRESS.json',dict(state='converged',epoch=e,updates=updates,time=time.time()));print('CONVERGED',name,e,flush=True)
