"""Copy each retained checkpoint from scratch to canonical storage and verify SHA256."""
from pathlib import Path
import json,hashlib,shutil,os
H=Path(__file__).resolve().parent;C=json.loads((H/'MANIFEST.json').read_text());R=Path(C['output']);O=H/'saved_checkpoints';O.mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
rows=[]
for seed in C['seeds']:
 for method in C['methods']:
  src=R/f'seed_{seed}'/'runs'/('STATE_'+method);assert json.loads((src/'COMPLETE.json').read_text())['passed'];plan=json.loads((src/'SNAPSHOT_PLAN.json').read_text());dst=O/f'seed_{seed}'/('STATE_'+method);dst.mkdir(parents=True,exist_ok=True)
  for cells in plan['observed_cells']:
   p=src/f'checkpoint_{cells:06d}.pt';q=dst/p.name;digest=sha(p)
   if not q.exists() or sha(q)!=digest:
    tmp=q.with_suffix('.copying');shutil.copy2(p,tmp);assert sha(tmp)==digest;os.replace(tmp,q)
   rows.append(dict(model='STATE',seed=seed,method=method,added_cells=cells,path=str(q.relative_to(H)),sha256=digest,bytes=q.stat().st_size))
  for name in ['SNAPSHOT_PLAN.json','COMPLETE.json']:shutil.copy2(src/name,dst/name)
manifest=dict(passed=True,checkpoints=rows,requested_budgets=C['budgets'],storage='Canonical holylabs storage; independent copies, not scratch symlinks',contents='Model weights, optimizer, training RNGs, sampler state, acquired-cell events/counts, round and exact added-cell budget',selection_rng_note='Stored selection RNG is not the original adaptive-selection stream: this run replays recorded actions. Training/model state checked against original.',panel_h_note='These replay checkpoints are STATE only. Existing panel H uses PRnet; its saved per-condition MSE supports replotting and regrouping without model rerun.')
(H/'CHECKPOINT_ARCHIVE_COMPLETE.json').write_text(json.dumps(manifest,indent=2));print('ARCHIVED',len(rows),'CHECKPOINTS',flush=True)
