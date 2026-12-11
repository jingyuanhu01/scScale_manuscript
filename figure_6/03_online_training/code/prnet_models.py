"""Unmodified pinned native PGM operations with the shared32D chemistry input."""
import ast,contextlib,io,os
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from common import NATIVE

def configure():
 torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
 torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True

def native_model(seed,device='cpu'):
 tree=ast.parse(NATIVE.read_text());tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ['PGM','PEncoder','PDecoder','PAdaptor']]
 scope={'torch':torch,'nn':nn};exec(compile(tree,str(NATIVE),'exec'),scope)
 torch.manual_seed(seed)
 with contextlib.redirect_stdout(io.StringIO()):
  model=scope['PGM'](x_dim=1977,c_dim=64,n_dim=10,hidden_layer_sizes=[128],z_dimension=64,adaptor_layer_sizes=[128],comb_adapt_dim=32,dr_rate=.05).to(device)
 for layer in model.modules():
  if isinstance(layer,nn.BatchNorm1d):
   nn.init.normal_(layer.weight,1.,.02)
   if layer.bias is not None:nn.init.zeros_(layer.bias)
  elif isinstance(layer,nn.Linear):
   nn.init.normal_(layer.weight,0.,.02)
   if layer.bias is not None:nn.init.zeros_(layer.bias)
 return model

class Adapter:
 def __init__(self,name,data,config='native'):
  assert name=='prnet';self.name=name;self.data=data;self.config=config
  self.model=native_model(data.model_seed)
  self.base_lrs=[1e-3*(.3 if config=='low_lr' else 1.)]
  self.opts=[torch.optim.Adam(self.model.parameters(),lr=self.base_lrs[0],weight_decay=1e-8,fused=False)]
  self.chem_pad=torch.cat([data.chem,torch.zeros(1,32,device='cpu')])
  # Fixed query noise is independent of both training and acquisition RNGs.
  noise=np.stack([np.random.default_rng(202611040000+10000*data.seed+int(data.table.legacy_pair_id.iloc[j] if np.isfinite(data.table.legacy_pair_id.iloc[j]) else 100000+j)).standard_normal((128,10)).astype(np.float32) for j in range(len(data.li))])
  self.query_noise=torch.as_tensor(noise,device='cpu')
 def step(self,batch,step,lr_factor=1.):
  self.model.train();d=self.data
  for group in self.opts[0].param_groups:group['lr']=self.base_lrs[0]*lr_factor
  cr=torch.randint(750,(len(batch['x']),),device='cpu',generator=d.gen)
  controls=d.ctrl[batch['line'],cr]
  noise=torch.randn(len(controls),10,device='cpu')
  y=self.model(controls,self.chem_pad[batch['drug']],noise);mu,v=y.chunk(2,1)
  loss=F.gaussian_nll_loss(mu,batch['x'],F.softplus(v))
  assert bool(torch.isfinite(loss)),'nonfinite PRnet GaussianNLL'
  self.opts[0].zero_grad(set_to_none=True);loss.backward();self.opts[0].step()
  return float(loss.detach())
 @torch.inference_mode()
 def predict(self,ids=None,query_count=128,chunk_pairs=16):
  self.model.eval();d=self.data
  ids=torch.arange(len(d.li),device='cpu') if ids is None else torch.as_tensor(ids,device='cpu',dtype=torch.long)
  q=d.query[:query_count];out=[];old=torch.backends.cuda.matmul.allow_tf32
  torch.backends.cuda.matmul.allow_tf32=False
  try:
   for start in range(0,len(ids),chunk_pairs):
    ix=ids[start:start+chunk_pairs];n=len(ix)
    control=d.ctrl[d.li[ix]][:,q].reshape(-1,1977)
    chem=d.chem[d.di[ix]][:,None].expand(n,query_count,32).reshape(-1,32)
    noise=self.query_noise[ix,:query_count].reshape(-1,10)
    y=self.model(control,chem,noise)[:,:1977]
    out.append(y.reshape(n,query_count,1977).mean(1))
  finally:torch.backends.cuda.matmul.allow_tf32=old
  return torch.cat(out)

