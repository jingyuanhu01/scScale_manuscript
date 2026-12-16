from pathlib import Path
import hashlib,json,os
ROOT=Path('@ROOT@/work')
B=Path(__file__).resolve().parents[1]; PRE=ROOT/'pretraining_cell_scaling'; C=ROOT/'c2s_description_pipeline'; CW=ROOT/'cellwhisperer_scaling'
D=B/'data/cohort_v1'; F=B/'outputs/features_v1'; R=B/'runs/heads_v1'; E=B/'outputs/evaluation_v1'; A=ROOT/'geneformer_pretraining_alignment/assets'
SIZES=[2220,4440,8880,17760,35520,71040,142080,222000]; RATES=[.025,.05,.1,.2,.4,.7]
HEAD_SEEDS=[2026092501,2026092502,2026092503]
SPLITS={'train':8000,'validation':5000,'test':10000}
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(obj,indent=2,default=lambda x:x.item())+'\n');os.replace(t,p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def specs():return read(B/'checkpoints.json')
def feature_path(i):return F/f'checkpoint_{i:02d}.npz'
def clean(v):
 import pandas as pd
 return 'not reported' if pd.isna(v) or str(v).strip().lower() in {'','unknown','na','nan','none','not reported'} else str(v).strip()
def description(r):
 m={k:clean(r[k]) for k in ['cell_type','tissue','disease','development_stage','sex','assay']}
 return f"Cell type: {m['cell_type']}. Tissue: {m['tissue']}. Sample disease annotation: {m['disease']}. Donor developmental stage: {m['development_stage']}. Donor sex: {m['sex']}. Sequencing assay: {m['assay']}."
def verify_code():
 for p,h in read(B/'scripts_manifest.json')['files'].items():assert sha(B/p)==h,('Submitted script changed',p)
 for p,h in read(B/'scripts_manifest.json').get('external',{}).items():assert sha(p)==h,('Pinned external source changed',p)
def assets_ok():
 for p,h in read(A/'manifest.json')['files'].items():assert sha(p)==h,('Asset changed',p)
def fingerprint(indices,counts):
 import numpy as np
 return hashlib.sha256(indices.astype('<i4').tobytes()+counts.astype('<i8').tobytes()).hexdigest()
