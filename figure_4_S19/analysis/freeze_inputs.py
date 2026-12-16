"""Bind the shared prompt to the local ordered test IDs and selected LoRA weights."""
from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
run=root/'storage/figure4_12800k_10k_20261211'
chat=run/'chat'
conv=chat/'data/conversations'
def read(path):
    return json.loads(path.read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
d=read(root/'generation.json')
sub=read(conv/'evaluation_subsets.json')
ids=sub['test']
assert len(set(ids))==len(ids)==d['n']==10000
assert len(sub['validation'])>=32 and not set(ids).intersection(sub['validation'])
assert set(ids)=={json.loads(row)['cell_index'] for row in (conv/'test.jsonl').open()}
pairs={}
for enc,levels in d['meta'].items():
    assert len(levels)==42 and len(set(map(tuple,levels)))==42
    bank=read(root/'work'/run.name/'encoders'/enc/'alignment/checkpoints.json')
    assert levels==[[r['n_cells'],r['pretraining_seed']] for r in bank[:42]]
    for m in ['mistral','qwen','gpt-oss','llama2','phi']:
        pair=m+'-'+enc
        folder=chat/'runs'/pair/'outputs/shared'
        assert read(folder/'COMPLETE.json')['training_complete']
        pairs[pair]=sha(folder/'best.pt')
assert len(pairs)==15
d.update(pairs=pairs,ids=ids,validation_ids=sub['validation'],test=sha(conv/'test.jsonl'),cohort=sha(run/'data/cohort/cells.parquet'))
out=run/'inference3/inputs.json'
out.parent.mkdir(exist_ok=True)
with out.open('x') as f:json.dump(d,f,indent=2)
print(out,sha(out))
