"""Select the recorded rounded median s from regenerated first-ten-increment fits."""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--fit-root',type=Path,required=True);a=p.parse_args()
d=pd.read_csv(a.fit_root/'12_first10_fit_20261115/burnin_estimates.csv');q=d[d.group.eq('new_line_new_drug')&d.fit_rounds.eq(10)].sort_values('burn_id');assert len(q)==12 and q.burn_id.nunique()==12 and q.bound.eq('none').all();s=round(float(q.s.median()),2)
path=a.fit_root/'comparison_unregularized_20261117/UNREGULARIZED_PARAMETERS.json';params=json.loads(path.read_text());params['s']=s;path.write_text(json.dumps(params,indent=2))
(a.fit_root/'REPRODUCED_S.json').write_text(json.dumps({'s':s,'burnins':12,'first_increments':10,'trajectories_per_burnin':4,'active_reference_s':239.38,'matches_reference':bool(np.isclose(s,239.38))},indent=2))
print('Selected s:',s)
