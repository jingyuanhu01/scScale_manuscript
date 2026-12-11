from pathlib import Path
import os,sys,json,time
import numpy as np,pandas as pd,torch
H=Path(__file__).resolve().parent;M=json.loads((H/'MANIFEST.json').read_text());ROOT=Path(M['output']);i=int(os.environ['SLURM_ARRAY_TASK_ID']);seed=i//4;method=M['methods'][i%4];sys.path.insert(0,str(H/f'seed_{seed}'))
from runtime import R,CFG,atomic_json,equal
from runtime_baselines import Runtime
from scipy.stats import mannwhitneyu
def tie_sum(c): return np.zeros(c.shape[1])
def mw_p(x,c,t): return np.nan_to_num(mannwhitneyu(x,c,axis=0,method="asymptotic",use_continuity=True).pvalue,nan=1.)
def bh(p):
 ix=np.argsort(p);q=np.empty_like(p);q[ix]=np.minimum(1,np.minimum.accumulate((p[ix]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q
torch.set_num_threads(16);torch.set_num_interop_threads(1)
out=R/'runs'/('STATE_'+method);assert json.loads((out/'COMPLETE.json').read_text())['passed'];assert json.loads((ROOT/'REFERENCE_COMPLETE.json').read_text())['passed']
rt=Runtime('STATE','44x94');rt.initialize_menu();ref=np.load(ROOT/'deg_reference.npz');assert np.array_equal(rt.ids,ref['pair_id']);truth=ref['sig'];sc=np.sort(rt.ctrl.numpy(),axis=1);ties=np.stack([tie_sum(c) for c in sc])
for path in sorted(out.glob('checkpoint_*.pt')):
 cells=int(path.stem.split('_')[1]);dest=out/f'deg_{cells:06d}.npz'
 if dest.exists():continue
 ck=torch.load(path,map_location='cpu',weights_only=False);rt.restore(ck['state']);rt.model.eval();before=rt.snapshot();means=[];qs=[];deltas=[];sigs=[];prec=[];recall=[];intersection=[];predcounts=[];truecounts=[]
 predfile=out/f'predicted_cells_{cells:06d}.npy';predall=np.lib.format.open_memmap(predfile,mode='w+',dtype='float32',shape=(len(rt.ids),128,1977))
 for start in range(0,len(rt.ids),8):
  js=rt.ids[start:start+8];batch=dict(ctrl_cell_emb=rt.se[rt.li[js]][:,rt.query].reshape(-1,2048),pert_emb=rt.chem[rt.di[js]].repeat_interleave(128,0))
  with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):y=rt.model(batch)
  y=y.float().reshape(len(js),128,1977).numpy();predall[start:start+len(js)]=y
  for k,j in enumerate(js):
   n=start+k;line=rt.ln[j];mean=y[k].mean(0);q=bh(mw_p(y[k],sc[line],ties[line]));delta=mean-rt.cm[line];sig=(q<.05)&(abs(delta)>=.1);inter=int((sig&truth[n]).sum());pc=int(sig.sum());tc=int(truth[n].sum());means.append(mean);qs.append(q);deltas.append(delta);sigs.append(sig);intersection.append(inter);predcounts.append(pc);truecounts.append(tc);prec.append(inter/pc if pc else np.nan);recall.append(inter/tc if tc else np.nan)
  if start%400==0:print('DEG',seed,method,cells,start,flush=True)
 predall.flush();del predall;equal(before,rt.snapshot())
 # Same mean predictions and RMSE as the already verified original curve.
 mse=((np.asarray(means,dtype=float)-np.load(R/'evaluation_means.npy')[rt.ids])**2).mean(1);saved=np.load(out/f"per_condition_{ck['round']:03d}.npz");np.testing.assert_allclose(mse,saved['mse'],rtol=0,atol=1e-7)
 np.savez_compressed(dest,pair_id=rt.ids,added_cells=cells,predicted_mean=means,q=qs,delta=deltas,sig=sigs,deg_precision=prec,deg_recall=recall,predicted_degs=predcounts,measured_degs=truecounts,intersection=intersection)
 atomic_json(out/'DEG_PROGRESS.json',dict(added_cells=cells,complete=True,time=time.time()))
atomic_json(out/'DEG_COMPLETE.json',dict(passed=True,seed=seed,method=method,snapshots=[int(p.stem.split('_')[1]) for p in sorted(out.glob('deg_*.npz'))]))
