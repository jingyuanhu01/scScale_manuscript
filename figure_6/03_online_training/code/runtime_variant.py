import numpy as np,pandas as pd
from runtime import H,CFG
from runtime_fixed import Runtime as FixedRuntime
class Runtime(FixedRuntime):
 def initialize_menu(self):
  super().initialize_menu();self.plan=pd.read_csv(H/'ITERATIVE_PLAN.csv');ix={b:i for i,b in enumerate(self.catalog.batch_id)};self.actions=self.plan.batch_id.map(ix).to_numpy(dtype=int);assert self.plan.total_cells.sum()==496000
 def select_bundle(self,method):
  if method!='iterative':return super().select_bundle(method)
  a=int(self.actions[len(self.used_actions)]);assert a in self.feasible();return a,float(self.plan.predicted_increment.iloc[len(self.used_actions)])
