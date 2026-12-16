"""Refit and render into a new directory from one materialized experiment."""
from pathlib import Path
import csv,json,os,shutil,subprocess,sys
import numpy as np
import pandas as pd

here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
f=root/'work/figure4_12800k_10k_20261211'
w=root/'storage'/f.name
inf=f/'inference3'
pre=root/'work/pretraining_cell_scaling/outputs'
fig=out/here.name
s20=out/'figure_S20'
data=fig/'data'
data.mkdir(parents=True)
shutil.copytree(here/'scripts',fig/'scripts')
for file in ('render.py','refit.R','data/panelA_icons.png','data/panelFG.csv'):
    shutil.copyfile(here/file,fig/file)
shutil.copytree(here.parent/s20.name,s20,ignore=shutil.ignore_patterns('final','results','confusion.csv'))
for src in [inf/'panelC_text12/scores.csv',inf/'accuracy_ceiling/accuracy.csv']:
    table=pd.read_csv(src)
    expected={(m+'-'+e,i,n,s) for e,levels in json.loads((root/'generation.json').read_text())['meta'].items()
              for i,(n,s) in enumerate(levels) for m in ('mistral','qwen','gpt-oss','phi','llama2')}
    assert len(table)==630 and set(zip(table.pair,table.cp,table.n,table.seed))==expected
    shutil.copyfile(src,data/src.name)
cell=pd.read_csv(pre/'cell_extension_12800k/scscale_heldout_pretraining/scscale_outer_pretraining_points.csv')
cell.rename(columns={'pretraining_seed':'sampling_seed','model_id':'source_id'}).to_csv(data/'pretraining_cell_mi_points_all_methods.csv',index=False)
umi='pretraining_umi_mi_points.csv'
shutil.copyfile(pre/'pretraining_umi_scaling/scscale_heldout'/umi,data/umi)
sys.path.insert(0,str(inf/'panelA_framework'))
import examples
cases=[examples.get(i) for i in (13762,13133)]
assert all(cases),'Inspect unparsed responses for the two selected examples'
(data/'examples.json').write_text(json.dumps(cases,indent=2))
z=np.load(w/'panelB_triptych/coords.npz')
assert list(z['ids'])==examples.d['ids']
families=['Neurons / glia','T cells','Myeloid','B / plasma cells','Epithelial','NK / innate lymphoid','Endothelial','Stromal / muscle','Other specified']
with open(inf/'panelD_accuracy/mapping.csv') as handle:
    lookup={r['label']:families.index(r['family']) for r in csv.DictReader(handle)}
np.savez_compressed(data/'maps.npz',code=[lookup[x] for x in z['labels'][:,0]],i=1668,
                    **{k:z[k] for k in ('low','high','xy','inv')})
subprocess.run(['Rscript','refit.R'],cwd=fig,check=True)
subprocess.run([sys.executable,'render.py'],cwd=fig,env={**os.environ,'FIG4_TABLES':'refit'},check=True)
subprocess.run([sys.executable,'aggregate.py',w/'accuracy_ceiling/counts.jsonl'],cwd=s20,check=True)
subprocess.run([sys.executable,'render.py'],cwd=s20,check=True)
