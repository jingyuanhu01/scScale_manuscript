import torch
class NewBatchSampler:
 def __init__(self):
  self.reset(torch.empty(0,dtype=torch.long))
 def reset(self,rows):
  self.rows=torch.as_tensor(rows,dtype=torch.long).clone()
  self.order=torch.empty(0,dtype=torch.long);self.cursor=0;self.exposure=torch.zeros(len(self.rows),dtype=torch.long)
 def draw(self,n,generator):
  assert len(self.rows)>0
  pieces=[]
  while n:
   if self.cursor==len(self.order):
    self.order=torch.randperm(len(self.rows),generator=generator);self.cursor=0
   k=min(n,len(self.order)-self.cursor);ix=self.order[self.cursor:self.cursor+k]
   self.exposure.index_add_(0,ix,torch.ones(k,dtype=torch.long))
   pieces.append(self.rows[ix]);self.cursor+=k;n-=k
  return torch.cat(pieces)
 def state_dict(self):
  return dict(rows=self.rows.clone(),order=self.order.clone(),cursor=self.cursor,exposure=self.exposure.clone())
 def load_state_dict(self,s):
  self.rows=s['rows'].clone();self.order=s['order'].clone();self.cursor=s['cursor'];self.exposure=s['exposure'].clone()
