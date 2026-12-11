import numpy as np
from scipy.sparse import csr_matrix
from runtime_variant import Runtime as ParentRuntime
from menu_baselines import posterior_features,badge_pick,typiclust_pick

class Runtime(ParentRuntime):
 def initialize_menu(self):
  super().initialize_menu()
  self.menu_weights=csr_matrix(self.bundle[:,self.ids].astype(float)/self.cost[:,None])
  assert np.allclose(np.asarray(self.menu_weights.sum(1)).ravel(),1.)
  # Independent deterministic projection RNG: no training or selection RNG consumed.
  rng=np.random.default_rng(2026112101)
  self.typi_projection=rng.choice([-1.,1.],size=(self.fixed_features.shape[1],128))/np.sqrt(128.)
  self.badge_projection=rng.choice([-1.,1.],size=(1977,256))/16.
  self.typi_pairs=self.fixed_features.numpy().astype(float)@self.typi_projection
  self.typi_actions=np.asarray(self.menu_weights@self.typi_pairs)
  self.pilot_mask=self.initial_counts[self.ids]>0

 def select_bundle(self,method):
  if method not in ['typiclust','badge']:return super().select_bundle(method)
  avail=self.feasible();assert len(avail)>0
  used=np.array(sorted(self.used_actions),dtype=int)
  if method=='typiclust':
   observed=np.concatenate([self.typi_pairs[self.pilot_mask],self.typi_actions[used]],axis=0)
   choice,score=typiclust_pick(self.typi_actions[avail],observed,20261121+len(used)*3)
  else:
   # Official ITERPERT regression BADGE uses a predictive-output kernel and
   # a training-posterior transform, not classifier hallucinated-label gradients.
   pair_features=self.predict(self.ids).astype(float)@self.badge_projection
   pair_features/=np.sqrt(np.mean(np.sum(pair_features*pair_features,axis=1))+1e-12)
   action_features=np.asarray(self.menu_weights@pair_features)
   observed=pair_features[self.counts[self.ids]>0]
   transformed=posterior_features(action_features,observed,sigma=0.1)
   choice,score=badge_pick(transformed[avail],transformed[used],self.sel_rng)
  result=int(avail[choice]);assert result in avail and np.isfinite(score)
  return result,score
