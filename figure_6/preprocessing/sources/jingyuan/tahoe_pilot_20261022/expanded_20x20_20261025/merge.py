from pathlib import Path
import numpy as np,json
W=Path(__file__).parent;parts=[np.load(W/f'targets_part{i}.npz') for i in range(8)];out={k:parts[0][k] for k in ['X','C','context','V','Q']}
for k in out:
 for p in parts[1:]:assert np.allclose(p[k],out[k])
for k in ['Y','Z','b','const']:out[k]=sum(p[k] for p in parts)
out['sig']=np.logical_or.reduce([p['sig'] for p in parts]);assert np.isfinite(out['Y']).all();assert (out['const']>0).all();np.savez_compressed(W/'targets.npz',**out);(W/'ENCODED.json').write_text(json.dumps({'groups':840,'basis':'plate6 controls only','cells_per_condition':1000,'genes':1977,'context_dimensions':5,'response_dimensions':50,'directions':128,'quantiles':257}));print('targets merged')
