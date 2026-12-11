"""Frozen author SE inference with native full-count tokenization, deterministic per UID."""
import argparse
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from omegaconf import OmegaConf
from safetensors.torch import load_file
from common import ROOT,save,sha,verify,seed
sys.path.insert(0,str(ROOT/'vendor'))
from state.emb.nn.model import StateEmbeddingModel
from state.emb.data import VCIDatasetSentenceCollator


def load():
    verify();receipt=json.loads((ROOT/'ASSETS_VERIFIED.json').read_text())
    cfg=OmegaConf.load(ROOT/'assets/config.yaml');cfg.model.dropout=0;cfg.model.batch_size=8
    cfg.embeddings[cfg.embeddings.current].all_embeddings=str(ROOT/'assets/protein_embeddings.pt')
    pe=torch.load(ROOT/'assets/protein_embeddings.pt',map_location='cpu',weights_only=False)
    assert isinstance(pe,dict) and len(pe)==19790
    model=StateEmbeddingModel(token_dim=5120,d_model=cfg.model.emsize,nhead=cfg.model.nhead,d_hid=cfg.model.d_hid,
        nlayers=cfg.model.nlayers,output_dim=cfg.model.output_dim,dropout=0,cfg=cfg,compiled=False)
    model.pe_embedding=torch.nn.Embedding.from_pretrained(torch.stack(list(pe.values())),freeze=True)
    state=load_file(str(ROOT/'assets/model.safetensors'),device='cpu')
    # safetensors may deduplicate the encoder/gene_embedding_layer tied weights.
    for a in ['0.weight','0.bias','1.weight','1.bias']:
        x,y='encoder.'+a,'gene_embedding_layer.'+a
        if x in state and y not in state:state[y]=state[x]
        if y in state and x not in state:state[x]=state[y]
    model.load_state_dict(state,strict=True);del state
    for p in model.parameters():p.requires_grad=False
    model=model.cuda().eval()
    genes=pd.read_csv(ROOT/'data/SE_GENE_VOCABULARY.csv');positions={g:i for i,g in enumerate(pe)}
    mapping=np.array([positions.get(g,-1) for g in genes.gene_symbol.fillna('')]);valid=mapping>=0
    assert valid.sum()>15000
    collator=VCIDatasetSentenceCollator(cfg,valid_gene_mask={'control':valid},
        ds_emb_mapping_inference={'control':mapping},is_train=False,precision=torch.bfloat16)
    return model,collator,cfg


@torch.inference_mode()
def encode_rows(model,collator,x,uids):
    result=[]
    # Per-UID seeds make cached embeddings independent of worker/shard/batch order.
    for start in range(0,len(uids),8):
        items=[]
        # Native collator samples genes; collate a cell at a time to freeze that sampling.
        batches=[]
        for j in range(start,min(start+8,len(uids))):
            torch.manual_seed(seed('SE_NATIVE_UID',uids[j])%(2**63-1));np.random.seed(seed('SE_NUMPY_UID',uids[j])%(2**32-1))
            assert float(x[j].sum())<5000000
            batches.append(collator([(torch.log1p(torch.tensor(x[j].toarray(),dtype=torch.float32)),j,'control',0)]))
        batch=[]
        for k in range(len(batches[0])):
            vals=[b[k] for b in batches]
            batch.append(torch.cat(vals,dim=0) if torch.is_tensor(vals[0]) else vals[0])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            _,_,_,emb,_=model._compute_embedding_for_batch(tuple(batch))
        a=emb.float().cpu().numpy();assert a.shape==(len(batches),2048) and np.isfinite(a).all();result.append(a)
    return np.concatenate(result)


def main(index):
    model,collator,cfg=load();groups=pd.read_csv(ROOT/'data/groups.csv');controls=groups[groups.kind=='control'].sort_values('cell_name')
    g=controls.iloc[index];out=ROOT/'se_controls'/f'g{g.group_id}.npy'
    if out.exists():return
    raw=sparse.load_npz(ROOT/'raw_controls'/f'g{g.group_id}.npz')
    c=pd.read_parquet(ROOT/'plan/SE_CONTROL_UIDS.parquet');uids=c[c.group_id==g.group_id].sort_values('order').cell_uid.tolist()
    start=time.monotonic();a=encode_rows(model,collator,raw,uids);tmp=out.with_suffix('.tmp.npy');np.save(tmp,a);tmp.replace(out)
    save(out.with_suffix('.json'),dict(group_id=int(g.group_id),cells=1000,dimensions=2048,
        embedding_sha256=sha(out),frozen_SE=True,native_counts=True,seconds=time.monotonic()-start,
        GPU=torch.cuda.get_device_name(),asset_receipt_sha256=sha(ROOT/'ASSETS_VERIFIED.json')))
    print('SE_CONTROL_COMPLETE',g.cell_name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);main(p.parse_args().index)
