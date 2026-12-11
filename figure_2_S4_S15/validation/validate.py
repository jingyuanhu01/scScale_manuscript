"""Verify input integrity, fitted score parity, and the exact final plot inventory."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
w=Path(__file__).resolve().parents[1]
for line in (w/'inputs/SHA256SUMS').read_text().splitlines():
 digest,name=line.split('  ',1)
 assert hashlib.sha256((w/name).read_bytes()).hexdigest()==digest,name
blocks=[]
for analysis,path in [('main','04_fit_models/results/all_scores.tsv'),('sensitivity','04_fit_models/supplementary/results/dogma_scores.tsv'),('sensitivity','04_fit_models/supplementary/results/batch_scores.tsv')]:
 z=pd.read_csv(w/path,sep='\t');z['analysis']=analysis
 if 'scoring_rank' not in z:z['scoring_rank']=0
 if 'group' not in z:z['group']='main'
 blocks.append(z)
actual=pd.concat(blocks,ignore_index=True)
expected=pd.read_csv(w/'validation/expected_scores.tsv',sep='\t')
keys=['analysis','method','scoring_rank','group','axis','target']
assert len(actual)==len(expected)==473
assert not actual.duplicated(keys).any()
z=actual.merge(expected,on=keys,suffixes=('_actual','_expected'),validate='one_to_one')
assert len(z)==473
errors={metric:float(np.max(np.abs(z[f'{metric}_actual']-z[f'{metric}_expected']))) for metric in ['r_squared','rmse']}
assert all(np.isfinite(v) and v<1e-8 for v in errors.values()),errors
conv=pd.read_csv(w/'04_fit_models/supplementary/results/convergence.tsv',sep='\t');assert len(conv)==198 and conv.convergence.eq(0).all()
b=pd.read_csv(w/'inputs/sensitivity/batch_centered_scores.tsv',sep='\t')
assert len(b)==2420 and b.groupby(['method','scoring_rank']).size().eq(110).all()
assert b.baseline_abs_error.max()<1e-4 and b.main_rank10_abs_error.max()<1e-5
assert b.max_batch_mean_after.max()<1e-8
names=['Figure2_B_PCA_ADT','Figure2_C_UMI','Figure2_D_PCA_ADT','Figure2_E_cell_number','Figure2_F_fixed_batch_cell_number','Figure2_G_batch_number','Figure2_H_R2_heatmap','Figure2_H_legend']
# The final exporter names G/H explicitly; inventory must match exactly.
expected_names={f'{name}.{ext}' for name in names for ext in ['png','pdf']}
actual_names={f.name for f in (w/'output/Figure2').iterdir() if f.suffix in ['.png','.pdf']}
assert actual_names==expected_names,(actual_names,expected_names)
assert {f.name for f in (w/'output/Supplementary').iterdir() if f.suffix in ['.png','.pdf']}=={f'{name}.{ext}' for name in pd.read_csv(w/'05_generate_plots/supplementary_filenames.tsv',sep='\t').basename for ext in ['png','pdf']}
result=dict(status='passed',fits=473,maximum_absolute_difference=errors,figure2_files=16,supplementary_files=24,representations_rerun=False)
(w/'validation/latest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
