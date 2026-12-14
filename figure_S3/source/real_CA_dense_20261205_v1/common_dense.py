import sys,json
from pathlib import Path
CODE=Path(__file__).resolve().parent
sys.path.insert(0,str(CODE.parent))
# Reuse tested exact PCA, thinning, score, stratification and file validation.
from common import (np,sp,sha,write_json,split_quota,nested_order,pca_prefixes,basis,score,noiseview)
P=json.loads((CODE/'protocol.json').read_text());ROOT=Path(P['runtime']);BASE=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/noise_cell_scaling_20261203_v1')
LAB=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
def rng(*a):return np.random.default_rng(np.random.SeedSequence([P['seed'],*map(int,a)]))
def ngrid(m):
    g=[n for n in P['n_grid'] if n<=m]
    if m<128000 and g[-1]!=m:g.append(m)
    return g
