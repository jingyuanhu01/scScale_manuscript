from pathlib import Path
import sys,os,json,hashlib,time
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);S=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1');O=H/'evaluation';O.mkdir(exist_ok=True);B=R/'evaluation';B.mkdir(exist_ok=True)
torch.set_num_threads(16);torch.set_num_interop_threads(1)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
verified=json.loads((H/'VERIFIED.json').read_text());checks={n:sha(R/n/'pilot.pt') for n in ['PRnet','STATE']}
assert all(checks[n]==verified['models'][n]['checkpoint_sha256'] for n in checks)
uid_audit=json.loads((R/'evaluation/UID_AUDIT.json').read_text());assert uid_audit['evaluation_overlap']==0
test=np.load(S/'test.npy',mmap_mode='r');assert test.shape==(1200,250,1977)
truth=np.stack([np.asarray(test[j],dtype=np.float64).mean(0) for j in range(1200)]);ref=np.load(S/'reference.npz')['means'];error=float(np.max(np.abs(truth-ref)));assert error<1e-5,error
T=pd.read_csv(S/'conditions.csv');assert np.array_equal(T.pair_id,np.arange(1200))
class Data:
 def __init__(self):
  self.ctrl=torch.from_numpy(np.load(R/'controls_expression.npy'));self.chem=torch.from_numpy(np.load(R/'chemical.npy'));self.li=torch.from_numpy(np.load(R/'line_index.npy'));self.di=torch.from_numpy(np.load(R/'drug_index.npy'));self.seed=0;self.model_seed=20261117;self.query=np.random.default_rng(20261027).choice(750,128,False)
d=Data();se=torch.from_numpy(np.load(R/'controls_SE.npy'));li=d.li.numpy();di=d.di.numpy();cm=d.ctrl.numpy().astype(np.float64).mean(1);response=truth-cm[li]
trainids=np.array(uid_audit['training_pair_ids']);oldl=np.isin(li,np.unique(li[trainids]));oldd=np.isin(di,np.unique(di[trainids]));groups=np.array([('pilot' if l else 'new')+'_line/'+('pilot' if u else 'new')+'_drug' for l,u in zip(oldl,oldd)])
assert set(np.flatnonzero(oldl&oldd))==set(trainids)

# Training curves and descriptive stability windows, independent of held-out results.
hist={n:pd.read_csv(R/n/'training.csv') for n in checks};stability={}
for n,h in hist.items():
 stability[n]={}
 for metric in ['loss','training_rmse']:
  before=float(h[metric].iloc[-10:-5].mean());after=float(h[metric].iloc[-5:].mean());stability[n][metric]={'epochs_31_35_mean':before,'epochs_36_40_mean':after,'improvement_percent':100*(before-after)/abs(before)}
# Both final checkpoints receive exactly the same heldout cells, control draws and genes.
from prnet_models import Adapter
predictions={};a=Adapter('prnet',d);a.model.load_state_dict(torch.load(R/'PRnet/pilot.pt',weights_only=False,map_location='cpu')['model']);a.model.eval()
with torch.inference_mode():predictions['PRnet']=a.predict(np.arange(1200),query_count=128,chunk_pairs=16).numpy().astype(np.float64)
print('PREDICTED PRnet',flush=True);del a
base=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_STATE_SE600M_20x10_20261026_v1');sys.path.insert(0,str(base/'runtime_overlay'));sys.path.insert(0,str(base/'vendor'))
from state.tx.models.state_transition import StateTransitionPerturbationModel
model=StateTransitionPerturbationModel(**json.loads((H/'architecture.json').read_text()));model.relu=torch.nn.Softplus();model.load_state_dict(torch.load(R/'STATE/pilot.pt',weights_only=False,map_location='cpu')['model']);model.eval();pred=[]
with torch.inference_mode():
 for start in range(0,1200,8):
  js=np.arange(start,min(start+8,1200));batch=dict(ctrl_cell_emb=se[d.li[js]][:,d.query].reshape(-1,2048),pert_emb=d.chem[d.di[js]].repeat_interleave(128,0))
  with torch.autocast('cpu',dtype=torch.bfloat16):y=model(batch)
  pred.append(y.float().reshape(len(js),128,1977).mean(1).numpy())
predictions['STATE']=np.concatenate(pred).astype(np.float64);print('PREDICTED STATE',flush=True)
# Training-only drug-agnostic response baseline, cell-weighted within each seen line; pooled fallback for new lines.
x=np.load(R/'pilot_expression.npy',mmap_mode='r');pp=np.load(R/'pilot_pair_ids.npy');pl=li[pp];pooled=np.zeros(1977);sums={};counts={}
for l in np.unique(pl):
 rows=np.flatnonzero(pl==l);sm=np.zeros(1977)
 for start in range(0,len(rows),1024):sm+=np.asarray(x[rows[start:start+1024]],dtype=np.float64).sum(0)
 delta=sm-len(rows)*cm[l];sums[int(l)]=delta;counts[int(l)]=len(rows);pooled+=delta
pooled/=len(pp);predictions['Drug-agnostic']=np.stack([cm[l]+(sums[int(l)]/counts[int(l)] if int(l) in sums else pooled) for l in li]);predictions['Zero-response']=cm[li].copy()
records=[];summaries=[]
for name,pred in predictions.items():
 assert pred.shape==(1200,1977) and np.isfinite(pred).all();delta=pred-cm[li];centered=delta-delta.mean(1,keepdims=True);target=response-response.mean(1,keepdims=True);den=np.linalg.norm(centered,axis=1)*np.linalg.norm(target,axis=1);rho=np.divide((centered*target).sum(1),den,out=np.full(1200,np.nan),where=den>1e-15)
 info=-.5*np.log1p(-np.clip(np.nan_to_num(rho),0,1-1e-12)**2);unclipped=-.5*np.log1p(-np.minimum(np.nan_to_num(rho)**2,1-1e-12));mse=((pred-truth)**2).mean(1);mae=np.abs(pred-truth).mean(1)
 table=pd.DataFrame(dict(model=name,pair_id=np.arange(1200),cell_line=T.cell_name,drug=T.drug,group=groups,response_mse=mse,response_rmse=np.sqrt(mse),response_mae=mae,signed_pearson=rho,information_nats=info,information_squared_correlation_nats=unclipped))
 # Correlation retrieval among drugs in the same line AND novelty group; tied top scores share credit.
 retrieval=np.full(1200,np.nan)
 for l in np.unique(li):
  for g in np.unique(groups):
   ix=np.flatnonzero((li==l)&(groups==g));n=len(ix)
   if n<2:continue
   aa=centered[ix];bb=target[ix];an=np.linalg.norm(aa,axis=1);bn=np.linalg.norm(bb,axis=1)
   sim=np.divide(aa@bb.T,an[:,None]*bn[None,:],out=np.zeros((n,n)),where=(an[:,None]*bn[None,:])>1e-15)
   ties=np.isclose(sim,sim.max(1,keepdims=True),rtol=1e-10,atol=1e-12);retrieval[ix]=np.diag(ties)/ties.sum(1)
 table['within_line_group_retrieval_top1']=retrieval;records.append(table)
 for g in ['all']+sorted(set(groups)):
  part=table if g=='all' else table[table.group==g]
  summaries.append(dict(model=name,group=g,conditions=len(part),heldout_cells=len(part)*250,information_nats=float(part.information_nats.mean()),response_rmse=float(np.sqrt(part.response_mse.mean())),mean_pair_rmse=float(part.response_rmse.mean()),response_mae=float(part.response_mae.mean()),signed_pearson=float(part.signed_pearson.mean()) if part.signed_pearson.notna().any() else None,valid_correlations=int(part.signed_pearson.notna().sum()),retrieval_top1=float(part.within_line_group_retrieval_top1.mean())))
 np.savez_compressed(B/(name.replace('-','_')+'_mean_predictions.npz'),pair_id=np.arange(1200),mean_prediction=pred)
pd.concat(records).to_csv(O/'heldout_per_condition.csv',index=False);summary=pd.DataFrame(summaries);summary.to_csv(O/'heldout_summary.csv',index=False)
assert checks=={n:sha(R/n/'pilot.pt') for n in checks}
report=dict(status='complete',training_stability=stability,heldout= summaries,checkpoint_sha256=checks,test_cell_uid_sha256=sha(S/'heldout_uids.parquet'),reference_mean_max_abs_difference=error,normalization='Existing fixed1977gene normalized log-expression, unchanged',information_definition='mean(-0.5*log1p(-clip(signed_Pearson,0,1-1e-12)^2));zero response information defined0 and Pearson undefined; squared-correlation variant also saved per condition',rmse_definition='sqrt(equal-condition mean of per-condition gene MSE);mean per-pair RMSE also saved',groups='Pilot144;pilotline/newdrug96;newline/pilotdrug576;newline/newdrug384. All combinations of original pilot lines and drugs are in training.',control_exposure='All20 lines have control exposure; new refers to perturbed training coverage',selection='Final40epoch checkpoints, no selection or retraining from this evaluation',prediction_count_per_condition=128,holdout_cells_per_condition=250,acquisition_started=False,time=time.time())
(O/'EVALUATION.json').write_text(json.dumps(report,indent=2));print(summary.to_string(index=False));print('EVALUATION COMPLETE',flush=True)
