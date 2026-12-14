from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
D=Path(__file__).resolve().parent
P=json.loads((D/'protocol.json').read_text());S=D.parent/P['source']
sys.path.insert(0,str(S))
import engine as e
from engine import sp,basis,score,nested_order,sha,write_json
OP=e.P
for file,key in [('protocol.json','source_protocol_sha256'),('engine.py','source_engine_sha256'),('run_rep.py','source_run_sha256'),('calibration/DOGMA.npz','source_calibration_sha256'),('STABLE_RANGES.json','source_stable_ranges_sha256')]:
    assert sha(S/file)==P[key],file
C=OP['selected'][0];assert C['dataset']=='DOGMA' and C['rank']==P['rank'] and OP['replicates']==P['replicates']
ref=np.load(S/'calibration/DOGMA.npz')
def totals(c,o):return np.asarray(c.sum(1)).ravel()+o
def bridge(hi,lo,ohi,olo,frac,rng):
    lost=(hi-lo).tocsr()
    assert lost.data.min(initial=0)>=0 and (ohi-olo).min()>=0
    lost.data=rng.binomial(lost.data.astype(np.int64),frac).astype(np.int32)
    lost.eliminate_zeros()
    mid=(lo+lost).tocsr()
    omid=olo+rng.binomial(ohi-olo,frac)
    return mid,omid
