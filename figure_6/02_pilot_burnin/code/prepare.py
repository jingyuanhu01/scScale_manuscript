from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,json,hashlib,os,time
H=Path(__file__).resolve().parent
R=Path(json.loads((H/'MANIFEST.json').read_text())['output'])
S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')
C=Path('/n/netscratch/rongma_lab/Lab/jingyuan/virtual_cell_fresh_start_20261112/cells')
P=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1/prepared')
def save(p,x):p.write_text(json.dumps(x,indent=2))
t=pd.read_csv(S/'conditions.csv');ids=t.loc[t.pilot,'pair_id'].to_numpy();assert len(ids)==144
held=pd.read_parquet(S/'heldout_uids.parquet');assert len(held)==300000 and held.cell_uid.is_unique
heldset=set(held.cell_uid)
def read(j):
 ledger=pd.read_parquet(C/f'p{j:03d}.parquet');x=np.load(C/f'p{j:03d}.npy',mmap_mode='r');assert len(x)==len(ledger)
 order=np.random.default_rng(20261117+int(j)).permutation(len(x));a=order[:len(x)//2];b=order[len(x)//2:]
 ledger=ledger.copy();ledger['pair_id']=j;ledger['source_row']=np.arange(len(x));ledger['split']='acquisition';ledger.loc[a,'split']='pilot_training'
 return j,ledger,np.asarray(x[a]).copy(),a,b
with ThreadPoolExecutor(max_workers=16) as ex:results=list(ex.map(read,ids))
ledger=pd.concat([x[1] for x in results],ignore_index=True);assert ledger.cell_uid.is_unique and not set(ledger.cell_uid)&heldset
assert len(ledger)==306753
ledger.to_parquet(R/'split_manifest.parquet',index=False)
arrays=[x[2] for x in results];x=np.concatenate(arrays);pairs=np.concatenate([np.full(len(a),j,dtype=np.int64) for j,_,a,_,_ in results]);assert len(x)==153338 and np.isfinite(x).all()
np.save(R/'pilot_expression.npy',x);np.save(R/'pilot_pair_ids.npy',pairs)
counts=ledger.groupby(['pair_id','split']).size().unstack();counts.to_csv(H/'split_counts.csv')
z=np.load(P/'panel.npz');assert np.array_equal(z['line'],t.line_index) and np.array_equal(z['drug'],t.drug_index)
ctrl=np.load(P/'controls.npy');chem=np.load(P/'chemical.npy');se=np.load(S/'controls_SE.npy')[:20];sce=np.load(S/'controls_expression.npy')[:20];sc=np.load(S/'chemical.npy')
assert ctrl.shape==(20,750,1977) and se.shape==(20,750,2048) and chem.shape==(60,32)
assert np.array_equal(ctrl,sce) and np.array_equal(chem,sc),'PRnet/STATE control or chemistry mismatch'
for name,a in [('controls_expression',ctrl),('controls_SE',se),('chemical',chem),('line_index',z['line']),('drug_index',z['drug'])]:np.save(R/(name+'.npy'),a)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=dict(training_cells=len(x),acquisition_cells=int((ledger.split=='acquisition').sum()),pairs=144,evaluation_cells_excluded=len(held),evaluation_overlap=0,duplicate_uids=0,controls=15000,controls_exposure='All20lines,750controls/line,shared frozen inputs; PRnet additionally trains on controls',same_controls_and_chemistry=True,split_sha256=sha(R/'split_manifest.parquet'),expression_sha256=sha(R/'pilot_expression.npy'),time=time.time())
save(H/'INPUTS_VERIFIED.json',receipt);save(R/'INPUTS_VERIFIED.json',receipt);print(json.dumps(receipt),flush=True)
