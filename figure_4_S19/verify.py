"""Validate supplied data, exported figures and optionally the numerical refits."""
import ast,csv,sys,json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def table(name,folder='data'):
    with (root/folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
for p in root.rglob('*.py'):ast.parse(p.read_text(),str(p))
for name in ['scores','accuracy']:
    rows=table(name)
    keys={(r['pair'],int(r['n']),int(r['seed'])) for r in rows}
    assert len(rows)==len(keys)==630
    assert len({k[0] for k in keys})==15
    assert len({k[1] for k in keys})==14 and {k[2] for k in keys}=={0,1,2}
    if name=='scores':expected=keys
    else:assert keys==expected
for name in ['pretraining_cell_mi_points_all_methods','pretraining_umi_mi_points']:
    cell='cell_mi' in name
    rows=table(name)
    levels={r['pretraining_cells' if cell else 'retention_rate'] for r in rows}
    assert len(levels)==(14 if cell else 7)
    assert len(rows)==len(levels)*48
    assert len({(r['target'],r['method'],r['pretraining_cells' if cell else 'retention_rate'],r['sampling_seed' if cell else 'pretraining_seed']) for r in rows})==len(rows)
    assert all(np.isfinite(float(r['I_heldout'])) for r in rows)
with np.load(root/'data/maps.npz',allow_pickle=False) as m:
    assert m['inv'].shape==(3,10000) and m['code'][int(m['i'])]==1
    assert all(np.isfinite(m[k]).all() for k in m.files)
for panel in ['4'+x for x in 'ABCDEFG']+['S19']:
    for ext in ['pdf','svg','png']:
        assert (root/'final'/('Figure'+panel+'.'+ext)).stat().st_size>1000
if '--refit' in sys.argv:
    for name,col in [('pretraining_cell_scaling_curves','I_fitted'),('pretraining_umi_anchored_curves','I_fitted'),('scScale_curves','I_fitted'),('ceilings','ceiling_pct'),('panelFG','n95_cells')]:
        a,b=[np.array([float(r[col]) if r[col]!='NA' else np.nan for r in table(name,d)]) for d in ['data','refit']]
        np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-7,equal_nan=True)
        print(name,len(a),'maximum absolute deviation',np.nanmax(abs(a-b)))
print('Figure 4 and S19 checks passed')
