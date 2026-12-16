from common import *
import torch,numpy as np,pandas as pd,random,math
from torch import nn
from torch.nn import functional as fn
class Head(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(128,512),nn.LayerNorm(512),nn.GELU(),nn.Linear(512,768))
 def forward(self,x):return fn.normalize(self.net(x),dim=-1)
def loss_fn(s,y):
 positive=y[:,None].eq(y[None,:]);p=s.masked_fill(~positive,-torch.inf)
 return .5*((s.logsumexp(1)-p.logsumexp(1)).mean()+(s.logsumexp(0)-p.logsumexp(0)).mean())
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def rng_state():return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(r):random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])
def save_pt(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');torch.save(obj,t);os.replace(t,p)
def load_data(index):
 cohort=read(D/'COMPLETE.json');assert sha(D/'cells.parquet')==cohort['files']['cells.parquet'];cells=pd.read_parquet(D/'cells.parquet');m=read(feature_path(index).with_suffix('.json'));assert m['status']=='PASS' and sha(feature_path(index))==m['sha256'];z=np.load(feature_path(index));assert np.array_equal(z['ids'],cells.soma_joinid.to_numpy());tm=read(F/'text.json');assert sha(F/'text.npz')==tm['sha256'] and sha(D/'targets.json')==tm['targets_sha256'];text=np.load(F/'text.npz');return cells,z['vectors'],dict(biobert=text['biobert'],minilm=text['minilm'])
@torch.no_grad()
def project(model,x):
 model.eval();return torch.cat([model(torch.as_tensor(x[i:i+512],device='cuda')) for i in range(0,len(x),512)]).cpu().numpy()
@torch.no_grad()
def retrieval(vectors,target_ids,text_bank):
 ids=np.unique(target_ids);bank=torch.as_tensor(text_bank[ids],device='cuda');truth=np.searchsorted(ids,target_ids);ranks=[];nll=[]
 for i in range(0,len(vectors),256):
  v=torch.as_tensor(vectors[i:i+256],device='cuda');s=v@bank.T/.07;y=torch.as_tensor(truth[i:i+256],device='cuda');answer=s[torch.arange(len(v),device='cuda'),y];higher=(s>answer[:,None]+1e-6).sum(1);ties=(torch.abs(s-answer[:,None])<=1e-6).sum(1);ranks.extend((1+higher.float()+(ties-1).float()/2).cpu().tolist());nll.extend((s.logsumexp(1)-answer).cpu().tolist())
 rank=np.array(ranks);df=pd.DataFrame(dict(target=target_ids,nll=nll,rr=1/rank,r1=rank<=1,r5=rank<=5,r10=rank<=10));return dict(nll=float(np.mean(nll)),mrr=float((1/rank).mean()),recall1=float((rank<=1).mean()),recall5=float((rank<=5).mean()),recall10=float((rank<=10).mean()),target_macro=df.groupby('target').mean().mean().to_dict(),cells=len(vectors),candidates=len(ids))
def optimizer(model):
 return torch.optim.AdamW([{'params':[p for p in model.parameters() if p.ndim>=2],'weight_decay':.01},{'params':[p for p in model.parameters() if p.ndim<2],'weight_decay':0.}],lr=.001,betas=(.9,.999),eps=1e-8)
def update(model,opt,x,y,text,step):
 model.train();factor=(step+1)/100 if step<100 else .5*(1+math.cos(math.pi*(step-100+1)/1900))
 for g in opt.param_groups:g['lr']=.001*factor
 opt.zero_grad(set_to_none=True);v=model(x);s=v@text[y].T/.07;loss=loss_fn(s,y);assert torch.isfinite(loss);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(norm);opt.step();return float(loss.detach())
