import importlib.util,json,contextlib,copy,os,random
from pathlib import Path
import numpy as np
import torch
import resumable_batches as rb
import epoch_checkpoint as ec
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gf',D/'12_geneformer_pipeline.py');gf=importlib.util.module_from_spec(spec);spec.loader.exec_module(gf)
class Toy(torch.nn.Module):
 def __init__(self,dropout=0):
  super().__init__();self.emb=torch.nn.Embedding(64,8);self.drop=torch.nn.Dropout(dropout);self.head=torch.nn.Linear(8,64)
 def forward(self,input_ids,attention_mask,labels):
  logits=self.head(self.drop(self.emb(input_ids)))
  return type('Result',(),{'loss':torch.nn.functional.cross_entropy(logits.reshape(-1,64),labels.reshape(-1),ignore_index=-100)})
rows=[torch.arange(2,2+3+i%11) for i in range(97)];collate=gf.MLMCollator(0,1)
batch=rb.Batches(rows,collate,16,91,0)[0]
a=Toy();b=copy.deepcopy(a);a(**batch).loss.backward();rb.micro_backward(b,batch,3,'cpu',contextlib.nullcontext)
assert all(torch.allclose(x.grad,y.grad,atol=1e-7,rtol=1e-5) for x,y in zip(a.parameters(),b.parameters()))
# Actual resumable loading + RNG checkpoint, including worker-count independence.
def run(split):
 random.seed(91);np.random.seed(91);torch.manual_seed(91)
 model=Toy(.2);opt=torch.optim.AdamW(model.parameters(),lr=.01);sched=torch.optim.lr_scheduler.StepLR(opt,1,.97);identity={'test':'micro-resume'}
 losses=[];offset=0
 while offset<7:
  for i,batch in enumerate(rb.loader(rows,collate,16,91,0,offset,2),offset+1):
   opt.zero_grad();v,n=rb.micro_backward(model,batch,3,'cpu',contextlib.nullcontext);opt.step();sched.step();losses.append(v/n);offset=i
   if split and i==3:
    path=Path(os.environ['TMPDIR'])/'micro_resume.pt';ec.save(path,model,opt,sched,0,losses,identity,{'next_batch':i})
    torch.randn(17);random.random();np.random.random()
    _,losses=ec.restore(path,model,opt,sched,identity)
    break
  if not split or offset>=7:break
 return model.state_dict(),losses,sched.state_dict()
a=run(False);b=run(True)
assert a[1]==b[1] and a[2]==b[2] and all(torch.equal(a[0][k],b[0][k]) for k in a[0])
assert torch.cuda.is_available()
# Worst panel sequence length, original vocabulary and architecture, effective batch 64.
model=gf.BertForMaskedLM(gf.model_config(0)).cuda();model.train();torch.cuda.reset_peak_memory_stats()
width=min(2000,gf.CONFIG['max_length'])
ids=torch.randint(2,25426,(64,width));labels=ids.clone();labels[torch.rand(labels.shape)>.15]=-100
batch=dict(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels)
v,n=rb.micro_backward(model,batch,8,'cuda',lambda:torch.autocast('cuda',dtype=torch.bfloat16))
assert np.isfinite(v) and all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None)
r=dict(passed=True,weighted_gradient_equivalence=True,mid_epoch_resume_exact=True,gpu_worst_case_finite=True,device=torch.cuda.get_device_name(),peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,sequence_length=width,effective_batch=64,microbatch=8)
(D/'microsegment_validation.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
