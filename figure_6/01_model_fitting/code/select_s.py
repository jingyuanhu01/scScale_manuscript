from pathlib import Path
import json
import numpy as np
import pandas as pd
h=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/virtual_cell_fresh_start_20261112/13_final_early_calibration_20261115')
p=h/'burnin_estimates.csv';d=pd.read_csv(p);q=d[d.group.eq('new_line_new_drug')&d.fit_rounds.eq(10)].sort_values('burn_id')
assert len(q)==12 and q.burn_id.nunique()==12 and q.bound.eq('none').all()
s=float(q.s.median())
r={'status':'selected_by_user','purpose':'Large-panel default s','s':s,'count_unit':'total mixture cells','estimator':'Median of 12 burn-in-specific new-line/new-drug joint s estimates','fit_rounds':10,'batch_cells':100,'trajectories_per_burnin':4,'source':str(p),'burnin_estimates':q[['burn_id','s']].to_dict('records'),'interpretation':'Pragmatic transfer default; not a direct large-panel estimate. Historical pooled shared calibration is retained separately.'}
(h/'LARGE_PANEL_DEFAULT.json').write_text(json.dumps(r,indent=2)+'\n')
(h.parent/'LARGE_PANEL_DEFAULT.json').write_text(json.dumps({'s':s,'count_unit':'total mixture cells','calibration_relative_path':'13_final_early_calibration_20261115/LARGE_PANEL_DEFAULT.json','purpose':'User-selected large-panel default'},indent=2)+'\n')
print(json.dumps(r,indent=2))
