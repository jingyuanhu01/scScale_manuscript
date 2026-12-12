"""Frozen official pretrained scGPT inference; atomic per-batch recovery, no optimizer."""
import os,sys,json,time,re,hashlib,argparse,fcntl
print("STARTUP: importing scGPT runtime",flush=True)
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy import sparse
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained';SOURCE=ROOT/'jingyuan/figure3_scvi';MODEL=ROOT/'foundation_panelB_gpu_transfer_bundle/Application/Layer 1A/models/scgpt_human';STORE=Path('/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained')
sys.path.insert(0,str(MODEL.parent/'scGPT_repo'))
from scgpt.model import TransformerModel
from scgpt.tokenizer import GeneVocab
from scgpt.data_collator import DataCollator
from scgpt.preprocess import binning
SEED=20260819

def atomic_npz(path,**values):
 tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**values);os.replace(tmp,path)

def main():
 print("STARTUP: runtime imported",flush=True)
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);args=p.parse_args()
 assert torch.cuda.is_available();torch.set_num_threads(4);np.random.seed(SEED);torch.manual_seed(SEED)
 manifest=json.loads((W/'MANIFEST.json').read_text());cfg=json.loads((MODEL/'args.json').read_text());vocab=GeneVocab.from_file(MODEL/'vocab.json')
 for token in ['<pad>','<cls>','<eoc>']:
  if token not in vocab:vocab.append_token(token)
 vocab.set_default_index(vocab['<pad>'])
 model=TransformerModel(ntoken=len(vocab),d_model=cfg['embsize'],nhead=cfg['nheads'],d_hid=cfg['d_hid'],nlayers=cfg['nlayers'],nlayers_cls=cfg['n_layers_cls'],n_cls=1,vocab=vocab,dropout=cfg['dropout'],pad_token=cfg['pad_token'],pad_value=cfg['pad_value'],do_mvc=True,do_dab=False,use_batch_labels=False,domain_spec_batchnorm=False,explicit_zero_prob=False,use_fast_transformer=False,pre_norm=False)
 print('LOADING pretrained checkpoint',flush=True)
 assert hashlib.sha256((MODEL/'best_model.pt').read_bytes()).hexdigest()==manifest['checkpoint_sha256']
 weights=torch.load(MODEL/'best_model.pt',map_location='cpu')
 def rename(k):
  for pattern,replacement in [(r'self_attn\._impl\.Wqkv\.','self_attn.in_proj_'),(r'self_attn\.Wqkv\.','self_attn.in_proj_'),(r'self_attn\._impl\.out_proj\.','self_attn.out_proj.')]:k=re.sub(pattern,replacement,k)
  return k
 weights={rename(k):v for k,v in weights.items()};state=model.state_dict();load={k:v for k,v in weights.items() if k in state and v.shape==state[k].shape}
 missing=[k for k in state if k not in load and not k.startswith('cls_decoder.')]
 assert not missing,missing
 model.load_state_dict(load,strict=False);model.requires_grad_(False);model.eval();model.cuda();del weights,state,load
 print('LOADED frozen encoder and MVC decoder',torch.cuda.get_device_name(),flush=True)
 collator=DataCollator(do_padding=True,pad_token_id=vocab['<pad>'],pad_value=cfg['pad_value'],do_mlm=False,do_binning=False,max_length=1200,sampling=True,keep_first_n_tokens=1)
 # Validate parity with the official collator for nonempty cells before reusing saved blocks.
 official=DataCollator(do_padding=True,pad_token_id=vocab['<pad>'],pad_value=cfg['pad_value'],do_mlm=False,do_binning=True,max_length=1200,sampling=True,keep_first_n_tokens=1)
 toy=[{'genes':torch.tensor([vocab['<cls>'],1,2,3]),'expressions':torch.tensor([cfg['pad_value'],1.,2.,2.])}]
 np.random.seed(SEED);torch.manual_seed(SEED);expected=official([{k:v.clone() for k,v in a.items()} for a in toy])
 np.random.seed(SEED);torch.manual_seed(SEED)
 for a in toy:a['expressions'][1:]=binning(a['expressions'][1:],n_bins=51)
 actual=collator(toy)
 assert all(torch.equal(actual[k],expected[k]) for k in expected)
 empty=collator([{'genes':torch.tensor([vocab['<cls>']]),'expressions':torch.tensor([float(cfg['pad_value'])])}]);assert empty['gene'].shape==(1,1)
 print('TOKENIZER_PARITY_AND_CLS_ONLY_PASS',flush=True)
 views=pd.read_csv(W/'views.csv');records=[];started=time.time()
 if args.smoke:
  views=views[((views.cohort=='native')&views.view_id.isin(['molecular_reference','umi_01_rep_01']))|((views.cohort=='network')&(views.view_id=='snapshot_f100'))]
 else:views=views[views['index']%args.shards==args.shard]
 for row in views.itertuples():
  out=STORE/('smoke' if args.smoke else 'outputs')/row.cohort/row.view_id;out.mkdir(parents=True,exist_ok=True)
  lock=(out/'lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'SUCCESS.json').exists() and not args.smoke:continue
  genes=pd.read_csv(SOURCE/'inputs'/row.cohort/'genes.csv').gene.astype(str).to_numpy(dtype=str);keep=np.array([g in vocab for g in genes]);genes=genes[keep];ids=np.array(vocab(genes.tolist()))
  x=sparse.load_npz(SOURCE/'inputs'/row.cohort/'views'/(row.view_id+'.npz'))[:,keep].tocsr();n=min(128,x.shape[0]) if args.smoke else x.shape[0]
  batch_dir=out/'batches';batch_dir.mkdir(exist_ok=True);begin=time.time();repeated=False
  with torch.inference_mode():
   gene_vectors=model.encoder(torch.as_tensor(ids,device='cuda').long()).unsqueeze(0)
   def infer(start,end):
    np.random.seed(SEED+int(row.index)*100000+start);torch.manual_seed(SEED+int(row.index)*100000+start)
    examples=[]
    for i in range(start,end):
     a=x.getrow(i);idx=a.indices;vals=a.data
     expr=torch.as_tensor(np.r_[cfg['pad_value'],vals]).float()
     if len(vals):expr[1:]=binning(expr[1:],n_bins=51)
     examples.append({'genes':torch.as_tensor(np.r_[vocab['<cls>'],ids[idx]]).long(),'expressions':expr})
    data=collator(examples);g=data['gene'].cuda();values=data['expr'].cuda();mask=g.eq(vocab['<pad>'])
    with torch.cuda.amp.autocast():
     encoded=model._encode(g,values,src_key_padding_mask=mask);z=encoded[:,0,:];pred=model.mvc_decoder(z,gene_vectors.expand(len(z),-1,-1))['pred'];latent=torch.nn.functional.normalize(z.float(),dim=1)
    z=latent.cpu().numpy();pred=pred.float().cpu().numpy();assert np.isfinite(z).all() and np.isfinite(pred).all()
    return z,pred
   for start in range(0,n,32):
    end=min(start+32,n);dest=batch_dir/f'{start:06d}.npz'
    if dest.exists() and not args.smoke:continue
    z,pred=infer(start,end)
    if args.smoke and start==0:
     z2,p2=infer(start,end);assert np.array_equal(z,z2) and np.array_equal(pred,p2);repeated=True
    atomic_npz(dest,latent=z,predicted_bins=pred)
    if start%320==0:print(json.dumps(dict(view=row.view_id,cohort=row.cohort,completed=end,total=n,seconds=round(time.time()-begin,2))),flush=True)
  chunks=[np.load(batch_dir/f'{i:06d}.npz') for i in range(0,n,32)];z=np.concatenate([c['latent'] for c in chunks]);pred=np.concatenate([c['predicted_bins'] for c in chunks]);meta=pd.read_csv(SOURCE/'inputs'/row.cohort/'metadata.csv.gz')
  atomic_npz(out/'inference.npz',latent=z,predicted_bins=pred,gene=genes,cell_id=meta.cell_id.astype(str).to_numpy(dtype=str)[:n]);rec=dict(cohort=row.cohort,view_id=row.view_id,cells=n,genes=len(genes),seconds=time.time()-begin,peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,repeated_batch_exact=repeated,checkpoint_sha256=manifest['checkpoint_sha256'],training=False)
  (out/'SUCCESS.json').write_text(json.dumps(rec,indent=2)+'\n');records.append(rec);print('COMPLETE',rec,flush=True)
  fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
 result=dict(device=torch.cuda.get_device_name(),seconds=time.time()-started,records=records,training=False)
 (W/('SMOKE.json' if args.smoke else f'inference_shard_{args.shard}.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
