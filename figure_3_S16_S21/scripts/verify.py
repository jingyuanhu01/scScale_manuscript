#!/usr/bin/env python3
"""Check compact plot data, retained analysis source, and the seven final PDFs."""
import ast,csv,hashlib,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd

def main():
 root=Path(__file__).resolve().parent.parent;errors=[]
 rows=list(csv.DictReader((root/'ANALYSIS_SOURCES.tsv').open(),delimiter='\t'))
 meta=json.loads((root/'PLOT_DATA.json').read_text())
 for row in rows:
  p=root/row['path']
  if hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:errors.append('Analysis source changed: '+row['path'])
 for path,record in meta['exports'].items():
  p=root/path
  if hashlib.sha256(p.read_bytes()).hexdigest()!=record['sha256']:errors.append('Plot table changed: '+path)
  frame=pd.read_csv(p)
  if len(frame)!=record['rows'] or list(frame.columns)!=record['columns']:errors.append('Plot table shape changed: '+path)
 n_py=n_nb=0
 for p in root.rglob('*'):
  if p.suffix=='.py':ast.parse(p.read_text());n_py+=1
  elif p.suffix=='.ipynb':
   for c in json.loads(p.read_text())['cells']:
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
   n_nb+=1
 def read(stage,name):return pd.read_csv(root/'data'/(stage+'_'+name))
 cards=read('08','05_all_metric_pearson_cards.csv');series=read('08','05_all_metric_depth_series.csv.gz')
 assert len(cards)==56 and cards.groupby('task_order').size().tolist()==[8,12,12,11,13]
 max_error=0
 for c in cards.itertuples():
  d=series[series.metric_id==c.metric_id];r=np.corrcoef(d.global_rna_information,d.metric_value_oriented)[0,1];max_error=max(max_error,abs(r-c.pearson_r))
 assert max_error<1e-10
 coords=read('03','coordinates.csv.gz');assert len(coords)==4*5868
 assert not coords[['cell_id','level_index']].duplicated().any()
 deg=read('06','detection.csv.gz');genes=deg.drop_duplicates('gene');assert len(genes)==4573 and (genes.direction=='Up').sum()==1983
 for stage in ['04','09','10']:
  c=read(stage,'centres.csv');e=read(stage,'edges.csv');assert len(c)==48 and len(e)==44 and c.is_root.sum()==4
 for stage in ['09','10']:
  network_recovery=read(stage,'recovery.csv');network_recovery=network_recovery[network_recovery.metric=='top_edge_overlap_fraction'].sort_values('depth_index')
  assert network_recovery.iloc[-1].value==1 and network_recovery.value.between(0,1).all()
 q=read('02','05_pseudotime_parameters.csv').set_index('parameter').estimate
 c=read('02','05_pseudotime_curve.csv');points=read('02','05_pseudotime_mi_points.csv')
 ratio=float(q.I_infinity/np.interp(points.U.max(),c.U,c.I_fitted));assert 1.18<ratio<1.20
 expected={f'Figure3{panel}.pdf' for panel in 'BCDE'}|{'FigureS16.pdf','FigureS21.pdf','FigureS21_scGPT.pdf'}
 actual={p.name for p in (root/'final').iterdir() if p.is_file() and not p.name.startswith('.')}
 assert actual==expected,(actual,expected)
 for name in expected:assert (root/'final'/name).read_bytes().startswith(b'%PDF-')
 for md in root.rglob('*.md'):
  for link in re.findall(r'\]\(([^)]+)\)',md.read_text()):
   if link=='validation.json' and '--report' in sys.argv:continue
   if '://' not in link and not (md.parent/link.split('#')[0]).exists():errors.append('Broken link: '+str(md)+': '+link)
 data=dict(status='passed' if not errors else 'failed',analysis_sources=len(rows),plot_tables=len(meta['exports']),python_sources_parsed=n_py,notebooks_parsed=n_nb,final_pdfs=len(expected),task_metrics=len(cards),maximum_metric_correlation_error=max_error,pseudotime_asymptote_ratio=ratio,raw_analysis_rerun=False,errors=errors)
 print(json.dumps(data,indent=2))
 if '--report' in sys.argv:(root/'validation.json').write_text(json.dumps(data,indent=2)+'\n')
 raise SystemExit(bool(errors))
if __name__=='__main__':main()
