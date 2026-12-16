from common import *
import argparse,numpy as np,pandas as pd,torch,pickle,time,importlib.util
from transformers import BertForMaskedLM,BertConfig,AutoTokenizer,AutoModel

def geneformer_forward(model,z,indices):
 out=[]
 with torch.inference_mode():
  for start in range(0,len(indices),64):
   ix=indices[start:start+64];lens=z['lengths'][ix];width=int(lens.max());x=np.zeros((len(ix),width),np.int64)
   for j,i in enumerate(ix):x[j,:lens[j]]=z['tokens'][z['offsets'][i]:z['offsets'][i+1]]
   ids=torch.as_tensor(x,device='cuda');mask=torch.arange(width,device='cuda')[None,:]<torch.as_tensor(lens,device='cuda')[:,None]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    h=model.bert(input_ids=ids,attention_mask=mask.long()).last_hidden_state
    pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
    pooled=torch.nn.functional.normalize(pooled,dim=1)
   out.append(pooled.float().cpu().numpy())
 return np.concatenate(out)

def load_model(i):
 r=specs()[i];assert sha(r['path'])==r['sha256'];saved=torch.load(r['path'],map_location='cpu',weights_only=False);m=BertForMaskedLM(BertConfig.from_dict(saved['config']));m.load_state_dict(saved['model'],strict=True);assert m.config.hidden_size==256 and m.config.num_hidden_layers==6;m.requires_grad_(False);m.cuda().eval();return m

def smoke():
 from scipy import sparse
 F.mkdir(parents=True,exist_ok=True);dest=F/'smoke.json'
 if dest.exists():assert read(dest)['status']=='PASS';return
 c=read(D/'COMPLETE.json');assert c['status']=='PASS';assert sha(D/'tokens.npz')==c['files']['tokens.npz'];z=np.load(D/'tokens.npz')
 # Independently invoke the original preprocessing implementation, using identical dictionaries.
 spec=importlib.util.spec_from_file_location('original_geneformer',PRE/'scripts/12_geneformer_pipeline.py');orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
 _,tokens,medians,pad,_=orig.dictionaries();ds=orig.RankDataset(sparse.load_npz(D/'panel_counts.npz'),np.load(D/'totals.npy'),tokens,medians)
 ix=np.linspace(0,len(z['ids'])-1,24,dtype=int)
 for i in ix:assert np.array_equal(ds[i].numpy(),z['tokens'][z['offsets'][i]:z['offsets'][i+1]])
 m=load_model(0);t=time.time();v=geneformer_forward(m,z,ix);assert np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=.02)
 before={k:x.detach().cpu().clone() for k,x in m.state_dict().items()};again=geneformer_forward(m,z,ix);assert np.array_equal(v,again);assert all(torch.equal(before[k],x.detach().cpu()) for k,x in m.state_dict().items());assert not any(x.grad is not None or x.requires_grad for x in m.parameters())
 write(dest,dict(status='PASS',native_tokenization_checks=len(ix),frozen_weights_verified=True,deterministic_features=True,seconds=time.time()-t,peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9));print('FEATURE SMOKE PASS',flush=True)

def extract(index):
 F.mkdir(parents=True,exist_ok=True);assert read(F/'smoke.json')['status']=='PASS';dest=feature_path(index);done=dest.with_suffix('.json')
 if done.exists():assert sha(dest)==read(done)['sha256'];return
 c=read(D/'COMPLETE.json');assert sha(D/'tokens.npz')==c['files']['tokens.npz'];z=np.load(D/'tokens.npz');m=load_model(index);parts=F/f'parts_{index:02d}';parts.mkdir(exist_ok=True);vectors=[];t=time.time()
 for start in range(0,len(z['ids']),2048):
  p=parts/f'{start:06d}.npz';pm=p.with_suffix('.json');ix=np.arange(start,min(start+2048,len(z['ids'])))
  if pm.exists():
   md=read(pm);assert md['checkpoint_sha256']==specs()[index]['sha256'] and md['tokens_sha256']==c['files']['tokens.npz'] and sha(p)==md['sha256'];a=np.load(p);assert np.array_equal(a['ids'],z['ids'][ix]);v=a['vectors']
  else:
   v=geneformer_forward(m,z,ix);assert np.isfinite(v).all();np.savez(p,ids=z['ids'][ix],vectors=v);write(pm,dict(checkpoint_sha256=specs()[index]['sha256'],tokens_sha256=c['files']['tokens.npz'],sha256=sha(p)))
  vectors.append(v);print('FEATURES',index,start+len(ix),len(z['ids']),flush=True)
 vectors=np.concatenate(vectors);tmp=dest.with_name(dest.stem+'.tmp.npz');np.savez(tmp,ids=z['ids'],vectors=vectors);os.replace(tmp,dest);write(done,dict(status='PASS',index=index,sha256=sha(dest),checkpoint_sha256=specs()[index]['sha256'],tokens_sha256=c['files']['tokens.npz'],cells=len(vectors),seconds=time.time()-t));print('FEATURE COMPLETE',index,flush=True)

def text():
 F.mkdir(parents=True,exist_ok=True)
 if (F/'text.json').exists():assert sha(F/'text.npz')==read(F/'text.json')['sha256'];return
 assets_ok();asset=read(A/'manifest.json');texts=read(D/'targets.json');outputs={};limits={}
 for name in ['biobert','minilm']:
  tok=AutoTokenizer.from_pretrained(asset[name],local_files_only=True);m=AutoModel.from_pretrained(asset[name],local_files_only=True).cuda().eval();m.requires_grad_(False);all_ids=tok(texts,truncation=False)['input_ids'];lengths=list(map(len,all_ids));limits[name]=dict(max_tokens=max(lengths),truncated_unique_texts=sum(l>256 for l in lengths) if name=='minilm' else 0)
  if name=='biobert':assert max(lengths)<=512,('BioBERT description would truncate',max(lengths))
  out=[]
  for start in range(0,len(texts),128):
   kw=dict(padding=True,return_tensors='pt',return_special_tokens_mask=True)
   if name=='minilm':kw.update(truncation=True,max_length=256)
   else:kw.update(truncation=False)
   inputs=tok(texts[start:start+128],**kw).to('cuda');special=inputs.pop('special_tokens_mask')
   with torch.inference_mode():
    h=m(**inputs).last_hidden_state;mask=inputs.attention_mask if name=='minilm' else inputs.attention_mask*(1-special);assert (mask.sum(1)>0).all();v=(h.float()*mask[:,:,None]).sum(1)/mask.sum(1)[:,None];v=torch.nn.functional.normalize(v,dim=1)
   out.append(v.cpu().numpy())
  outputs[name]=np.concatenate(out);assert np.isfinite(outputs[name]).all();del m;torch.cuda.empty_cache()
 np.savez(F/'text.npz',**outputs);write(F/'text.json',dict(status='PASS',sha256=sha(F/'text.npz'),targets_sha256=sha(D/'targets.json'),assets_sha256=sha(A/'manifest.json'),token_audit=limits));print('TEXT COMPLETE',limits,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--text',action='store_true');ap.add_argument('--index',type=int);a=ap.parse_args()
 if a.smoke:smoke()
 elif a.text:text()
 else:extract(a.index)
