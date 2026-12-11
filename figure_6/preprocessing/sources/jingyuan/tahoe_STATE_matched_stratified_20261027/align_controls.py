from pathlib import Path
import numpy as np,pandas as pd,json
W=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_matched_stratified_20261027');P=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_pilot/expanded_20x20_20261025');S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1');cfg=json.loads((W/'PANEL.json').read_text());m=pd.read_parquet(S/'plan/SE_CONTROL_UIDS.parquet');ctrl=np.load(R/'controls_expression.npy');receipt=[]
for i,line in enumerate(cfg['training_lines']):
 g=m[m.cell_name==line].sort_values('order').iloc[:750];gid=int(g.group_id.iloc[0]);ctrl[i]=np.load(P/'normalized'/f'g{gid:03d}.npy')[g.group_cell_index.to_numpy()];receipt.append(g)
np.save(R/'controls_expression_corrected.npy',ctrl);(R/'controls_expression_corrected.npy').replace(R/'controls_expression.npy');pd.concat(receipt).to_parquet(R/'actual_cached_control_uids.parquet',index=False)
if (R/'reference.npz').exists():(R/'reference.npz').rename(R/'reference_before_control_alignment.npz')
print('Control subset aligned by exact UID; pilot training unchanged',flush=True)
