"""Static provenance and manuscript-number checks; never fits or trains anything."""
from pathlib import Path
import ast,csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1]
errors=[]
for r in json.loads((ROOT/'provenance/source_map.json').read_text()):
 p=ROOT/r['path']
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r['sha256']:errors.append('Hash mismatch: '+str(p))
for p in ROOT.rglob('*.py'):
 if not any(x in p.parts for x in ['.cache','.work','data']):
  try:ast.parse(p.read_text(),filename=str(p))
  except SyntaxError as e:errors.append(str(e))
protocol=json.loads((ROOT/'manifests/protocol.json').read_text());assert protocol['common_prefix_cells']==4000 and protocol['policy_plan_cells']==496000 and protocol['budget_cells']==500000
with (ROOT/'03_online_training/results/panel_F/mean_sd.csv').open() as f:rows=list(csv.DictReader(f))
values={(r['model'],r['method']):float(r['mean']) for r in rows}
assert values['PRnet','iterative']==129000 and values['PRnet','random']==198000 and values['STATE','iterative']==44000
for suffix in ['.npy','.npz','.pt','.pth','.h5ad','.parquet']:
 for p in ROOT.rglob('*'+suffix):
  if not any(x in p.parts for x in ['.cache','.work','data']):errors.append('Data/checkpoint in publication tree: '+str(p))
print(json.dumps({'passed':not errors,'errors':errors,'shared_prefix_cells':4000,'policy_selected_cells':496000,'panel_F_matches_manuscript':True,'analysis_reruns':0},indent=2))
sys.exit(bool(errors))
