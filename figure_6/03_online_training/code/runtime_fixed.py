import hashlib
import numpy as np,torch
from runtime import Runtime as BaseRuntime,equal
class Runtime(BaseRuntime):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  before=self.snapshot();self.pilot_predictions=self.predict(self.ids);equal(before,self.snapshot());response=self.pilot_predictions-self.cm[self.ln[self.ids]];features=np.concatenate([self.static_cell,self.static_drug,self.normalize(response)],axis=1)/np.sqrt(3);self.fixed_features=torch.from_numpy(features.astype(np.float32));self.fixed_kernel_sha256=hashlib.sha256(self.fixed_features.numpy().tobytes()).hexdigest()
 def select_bundle(self,method):
  if method!='iterpert_fixed':return super().select_bundle(method)
  avail=self.feasible();assert len(avail);mat=self.bundle[avail];fresh=self.ids[self.counts[self.ids]==0];v=np.zeros(4136)
  if len(fresh):
   f=self.fixed_features;where=np.full(4136,-1);where[self.ids]=np.arange(len(self.ids));seen=self.ids[self.counts[self.ids]>0];b=f[where[seen]];bn=(b*b).sum(1)
   for begin in range(0,len(fresh),128):
    js=fresh[begin:begin+128];x=f[where[js]];v[js]=torch.clamp((x*x).sum(1)[:,None]+bn[None,:]-2*(x@b.T),min=0).min(1).values.numpy()
  values=(mat@v)/self.cost[avail]
  if not np.any(values>0):values=-(mat@self.counts.astype(float))/self.cost[avail]
  score=float(values.max());candidates=avail[np.isclose(values,score,rtol=1e-10,atol=1e-12)];return int(self.sel_rng.choice(candidates)),score
 def verify_fixed_kernel(self):
  initial=self.snapshot();a=self.select_bundle('iterpert');self.restore(initial);b=self.select_bundle('iterpert_fixed');assert a==b,(a,b);self.restore(initial)
  v=self.train_step(None,1e-4);assert np.isfinite(v)
  # Fixed selection never calls current-model predictions, even after model updates.
  saved=self.predict
  def forbidden(*args,**kwargs):raise AssertionError('Fixed-kernel selector accessed current predictions')
  self.predict=forbidden
  self.restore(initial);c=self.select_bundle('iterpert_fixed');assert c==b
  self.train_step(None,1e-4);self.sel_rng.bit_generator.state=initial['selection_rng'];d=self.select_bundle('iterpert_fixed');assert d==b
  self.predict=saved;self.restore(initial);assert hashlib.sha256(self.fixed_features.numpy().tobytes()).hexdigest()==self.fixed_kernel_sha256;equal(initial,self.snapshot())
  return dict(passed=True,first_action_matches_adaptive=True,model_updates_do_not_change_fixed_score=True,selection_cannot_access_current_predictions=True,validation_state_fully_restored=True,kernel_sha256=self.fixed_kernel_sha256,finite_loss=v)
