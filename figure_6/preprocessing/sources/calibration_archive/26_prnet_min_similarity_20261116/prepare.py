from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import spearmanr,pearsonr
H=Path(__file__).resolve().parent;B=H.parent;D=B/'25_prnet_nearest_similarity_20261116'
z=np.load(D/'prnet_embeddings.npz');panel=np.load('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_prnet_online_2million_20261103_v1/prepared/panel.npz');li=panel['line'];di=panel['drug'];pilot=pd.read_csv(B/'02_simulation_design/design/burnin_combinations.csv');pairs=pd.read_csv(D/'target_pair_similarities.csv');r=pd.read_csv(D/'prnet_similarity_inputs.csv');rows=[];pr=[]
for i,bid in enumerate(z['burn_id'].astype(str)):
 p=pilot[pilot.burn_id.eq(bid)].pair_id.to_numpy();pl=np.unique(li[p]);pdg=np.unique(di[p])
 def sim(e):
  u=e/np.linalg.norm(e,axis=1)[:,None];return np.clip(u@u.T,-1,1)
 cs=sim(z['cell_embeddings'][i])[:,pl].min(1);ds=sim(z['drug_embeddings'][i])[:,pdg].min(1)
 for tid,q in pairs[pairs.burn_id.eq(bid)].groupby('trajectory_id'):
  targets=q.pair_id.to_numpy();rows.append(dict(trajectory_id=tid,similarity_cell=float(cs[li[targets]].mean()),similarity_drug=float(ds[di[targets]].mean())))
  for t in targets:pr.append(dict(trajectory_id=tid,burn_id=bid,pair_id=int(t),min_cell_similarity=float(cs[li[t]]),min_drug_similarity=float(ds[di[t]])))
r=r.drop(columns=['similarity_cell','similarity_drug']).merge(pd.DataFrame(rows),on='trajectory_id',validate='one_to_one');r.to_csv(H/'prnet_similarity_inputs.csv',index=False);pd.DataFrame(pr).to_csv(H/'target_pair_similarities.csv',index=False)
source=(D/'fit.py').read_text().replace('nearest-pilot','minimum-pilot').replace('PRnet nearest-line','PRnet minimum-line').replace('PRnet nearest-drug','PRnet minimum-drug')
(H/'fit.py').write_text(source)
manifest={'source_embeddings':str(D/'prnet_embeddings.npz'),'similarity':'Minimum cosine similarity across pilot lines/drugs for each target; average those target-specific minima over ten target pairs. Pilot membership includes self but minimum is not forced to 1.','meaning':'Similarity to the most dissimilar pilot member, not nearest-neighbor similarity.','other_settings':'Same fixed coverage model, s=239.38, signed round10 endpoint loss, equal burn-in/group weighting, no shrinkage, and within-burn-in/group normalization as maximum-similarity fit.'}
(H/'SIMILARITY_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
