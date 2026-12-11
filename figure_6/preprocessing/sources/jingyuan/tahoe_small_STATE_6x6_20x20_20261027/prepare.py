from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
W=Path(__file__).resolve().parent
R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_small_STATE_6x6_20x20_20261027')
R.mkdir(parents=True,exist_ok=True)
P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_pilot/expanded_20x20_20261025')
S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1')
L=W.parent/'tahoe_small_protocol_6x6_20x20_20261027'
F=W.parent/'tahoe_full_panel_20drug_10line_20261026'
sys.path.insert(0,str(F/'bank/pythonlibs'))
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
G=pd.read_csv(P/'groups.csv');T=pd.read_csv(L/'training_conditions.csv');lines=sorted(T.cell_name.unique());drugs=sorted(T.drug.unique())
train=np.lib.format.open_memmap(R/'train.npy',mode='w+',dtype='float32',shape=(400,1000,1977))
for i,r in enumerate(T.itertuples()):train[i]=np.load(P/'normalized'/f'g{r.group_id:03d}.npy')
train.flush();del train
C=G[(G.plate=='plate6')&(G.kind=='control')].set_index('cell_name');se=[];cm=[];provenance=[]
for line in lines:
 gid=int(C.loc[line,'group_id']);path=S/'se_controls'/f'g{gid}.npy';receipt=json.loads(path.with_suffix('.json').read_text());assert receipt['frozen_SE'] and receipt['native_counts']
 a=np.load(path);assert a.shape==(1000,2048);se.append(a)
 cm.append(np.load(P/'normalized'/f'g{gid:03d}.npy').mean(0));provenance.append(dict(line=line,source=str(path),**receipt))
np.save(R/'controls.npy',np.array(se));np.save(W/'control_means.npy',np.array(cm))
meta=pd.read_csv(F/'drugs.csv');gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);fps=[];names=[]
for r in meta.itertuples():
 if not isinstance(r.canonical_smiles,str):continue
 mol=Chem.MolFromSmiles(r.canonical_smiles)
 if mol is None:continue
 x=np.zeros(2048);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),x);fps.append(x);names.append(r.drug.strip().casefold())
svd=TruncatedSVD(n_components=32,random_state=20261027);z=svd.fit_transform(np.array(fps));z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
chem=np.array([z[names.index(d.strip().casefold())] for d in drugs]);np.save(W/'chemical.npy',chem.astype('float32'));np.save(W/'chemical_svd.npy',svd.components_)
T.to_csv(W/'conditions.csv',index=False)
b=np.load(L/'prepared.npz');np.save(W/'truth.npy',b['truth']);np.save(W/'pilot.npy',b['pilot'])
# Retain stable source-row IDs; no raw data are copied to the laptop.
import shutil
shutil.copyfile(L/'test_rows.csv.gz',W/'test_rows.csv.gz')
config=json.loads((S.parent/'tahoe_STATE_gain_calibration_20261026_v1/TRAINING_CONFIG.json').read_text())['architecture']
config.update(input_dim=2048,output_dim=1977,gene_dim=1977,hvg_dim=1977,pert_dim=32,hidden_dim=256,n_encoder_layers=2,n_decoder_layers=2,predict_residual=False,embed_key='X_state',output_space='gene',gene_decoder_bool=False)
config['transformer_backbone_kwargs'].update(hidden_size=256,intermediate_size=1024,num_hidden_layers=4,num_attention_heads=8,num_key_value_heads=8,head_dim=32)
(W/'architecture.json').write_text(json.dumps(config,indent=2))
plan=dict(status='PREPARED',model='official STATE SE-input / gene-output variant; four-layer width-256 ST',frozen_cell_encoder='SE-600M',SE_assets=json.loads((S/'ASSETS_VERIFIED.json').read_text()),controls=provenance,drug_features='Morgan 2048bits radius2, SVD32 fit once on structure metadata, unit norm; frozen',pilot='6x6, 36000 treated cells, two exact shuffled epochs',pilot_updates=74,additional='20x20 including pilot; 364 additional pairs x1000 cells',additional_updates_per_step=20,replay='2 new-condition sets +6 previous-condition sets, each128 cells: 25% new /75% replay',trajectory_repeats=2,trajectories=8,evaluate_steps=[0]+list(range(10,365,10))+[364],test='400 matching plate14 conditions x250 held-out cells, source-plate6 control inputs; compare plate-matched gene responses',acquisition='NN>NE>EN>EE then fewest acquired cells; random ties',iterpert='equal normalized kernels: SE control mean, chemistry, current ST gene-response mean; not latent-response kernel',limitations=['SE pretraining may include Tahoe','inherited gene panel and UMI-thinned targets','same-identity separate-plate test, not new drug/line transfer','SE-input gene-output official variant, not separately supervised latent plus decoder variant'],preparation_complete=True)
(W/'DESIGN.json').write_text(json.dumps(plan,indent=2));print('PREPARED',flush=True)
