"""Replay the recorded burn-in epoch budgets; do not reselect a stopping point.
Historical adaptive plateau logic is retained separately in continue_training.py.
Writes reproduced/<model>/convergence/pilot.pt; original reference weights remain intact.
"""
from pathlib import Path
src=Path(__file__).with_name('train.py').read_text()
exec(compile(src.split("print('LOADED',name")[0],str(Path(__file__).with_name('train.py')),'exec'),globals())
O=R/'reproduced'/name/'convergence';O.mkdir(parents=True,exist_ok=True)
assert not (O/'pilot.pt').exists(),'Use a new work directory for a new replay'
torch.set_num_threads(16)
epochs={'PRnet':100,'STATE':428}[name]
updates=0;history=[]
for epoch in range(1,epochs+1):
 losses=[]
 for batch in plan():
  value=step(batch,epoch);assert np.isfinite(value);losses.append(value);updates+=1
 rmse=probe();history.append({'epoch':epoch,'updates':updates,'loss':float(np.mean(losses)),'training_rmse':rmse})
 pd.DataFrame(history).to_csv(O/'training.csv',index=False)
 print(name,'epoch',epoch,'updates',updates,'loss',history[-1]['loss'],flush=True)
ckpt(O/'pilot.pt',snapshot(epochs=epochs,updates=updates,history=history,training_cells=len(d.x),split_sha256=json.loads((R/'INPUTS_VERIFIED.json').read_text())['split_sha256'],model_name=name))
save(O/'REPRODUCTION.json',dict(model=name,epochs=epochs,updates=updates,selection='Recorded original stopping epoch; not a new plateau or heldout selection',sha256=hashlib.sha256((O/'pilot.pt').read_bytes()).hexdigest(),bitwise_original_equivalence_not_claimed=True))
