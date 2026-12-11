from pathlib import Path
import os,sys,json,time,hashlib,shutil
import numpy as np,pandas as pd
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/H.name;W=R/'panel_g_original';W.mkdir(exist_ok=True);O=H/'panel_g_original';O.mkdir(exist_ok=True)
sys.path.insert(0,str(H));from deg_math_original import mw_p,tie_sum,bh,selftest
q=pd.read_csv(H/'conditions.csv').sort_values('pair_id');assert np.array_equal(q.pair_id,np.arange(4136));stage=sys.argv[1]
def save(p,v):p.write_text(json.dumps(v,indent=2))
if stage=='setup':
 errs=selftest();control=np.load(R/'query_controls_expression.npy');assert control.shape==(44,750,1977);np.save(W/'control_mean.npy',control.mean(1));sc=np.sort(control,axis=1);np.save(W/'sorted_controls.npy',sc);np.save(W/'control_ties.npy',np.stack([tie_sum(a) for a in sc]));tasks=[];alignment=[]
 for seed in range(3):
  for method in ['random','iterative','badge','iterpert_fixed']:
   root=R/'per_cell_predictions'/f'seed_{seed}'/('STATE_'+method);files={int(p.stem.split('_')[-1]):p for p in root.glob('cells_*.npy')};budgets=sorted(files);use=set()
   for b in [100000,200000,300000,400000,500000]:
    lo=max(v for v in budgets if v<=b);hi=min(v for v in budgets if v>=b);use.update([lo,hi]);alignment.append(dict(seed=seed,method=method,added_cells=b,lower=lo,upper=hi,interpolated=lo!=hi))
   for b in sorted(use):
    assert np.load(files[b],mmap_mode='r').shape==(4136,128,1977)
    for chunk in range(4):tasks.append(dict(seed=seed,method=method,budget=b,chunk=chunk,path=str(files[b])))
 pd.DataFrame(alignment).to_csv(O/'budget_alignment.csv',index=False);save(H/'PANEL_G_ORIGINAL_TASKS.json',tasks)
 save(O/'SETUP.json',dict(passed=True,selftest_errors=errs,prediction_tasks=len(tasks),reference_tasks=16,controls='750 original query controls per line, inference/reference use only; no training changed',reference='First min(128, available) fixed measured heldout rows per pair; all available rows retained for low-count pairs',deg='two-sided asymptotic Mann–Whitney, ties+continuity, BH q<.05 and abs mean log-expression delta>=.1',precision='intersection(predicted significant, measured significant)/predicted significant; no sign requirement; no top-k',undefined='NaN when no predicted DEGs; common finite pair mask across four methods within seed/budget',cpu_concurrency=64));print('SETUP',len(tasks),flush=True)
elif stage in ['reference','predict']:
 ix=int(os.environ['SLURM_ARRAY_TASK_ID']);sc=np.load(W/'sorted_controls.npy',mmap_mode='r');cm=np.load(W/'control_mean.npy');ties=np.load(W/'control_ties.npy');started=time.time()
 if stage=='reference':
  ids=np.array_split(np.arange(4136),16)[ix];out=W/f'reference_{ix:02d}.npz';old=np.load(R.parent/'panel_g_deg_replay_20261122/heldout_250.npy',mmap_mode='r');oldq=pd.read_csv(H.parent/'panel_g_deg_replay_20261122/seed_0/conditions.csv');oldmap={int(j):k for k,j in enumerate(oldq.loc[oldq.eligible,'pair_id'])}
 else:
  task=json.loads((H/'PANEL_G_ORIGINAL_TASKS.json').read_text())[ix];ids=np.array_split(np.arange(4136),4)[task['chunk']];pred=np.load(task['path'],mmap_mode='r');out=W/f"pred_s{task['seed']}_{task['method']}_{task['budget']:06d}_{task['chunk']}.npz";truth=np.load(W/'truth.npz')['sig']
 if out.exists():print('EXISTS',out);sys.exit(0)
 sigs=[];counts=[];precision=[];intersection=[]
 for j in ids:
  line=int(q.line_index.iloc[j])
  if stage=='reference':a=np.asarray(old[oldmap[j],:128]) if j in oldmap else np.load(R/'references'/f'g{j:04d}.npy')[:128]
  else:a=np.asarray(pred[j])
  assert a.ndim==2 and a.shape[1]==1977 and 2<=len(a)<=128 and (stage=='reference' or len(a)==128) and np.isfinite(a).all();qq=bh(mw_p(a,sc[line],ties[line]));delta=a.mean(0)-cm[line];sig=(qq<.05)&(abs(delta)>=.1);sigs.append(sig);counts.append(int(sig.sum()))
  if stage=='predict':
   hit=int((sig&truth[j]).sum());intersection.append(hit);precision.append(hit/counts[-1] if counts[-1] else np.nan)
 np.savez_compressed(out,pair_id=ids,sig=np.array(sigs),counts=counts,precision=precision,intersection=intersection);print('DONE',stage,ix,'seconds',time.time()-started,flush=True)
elif stage=='merge_reference':
 z=[np.load(W/f'reference_{i:02d}.npz') for i in range(16)];ids=np.concatenate([a['pair_id'] for a in z]);assert np.array_equal(ids,np.arange(4136));sig=np.concatenate([a['sig'] for a in z]);np.savez_compressed(W/'truth.npz',pair_id=ids,sig=sig,counts=sig.sum(1));shutil.copy2(W/'truth.npz',O/'truth.npz')
 # Exact recovery of the old measured labels on the original eligible pairs.
 old=np.load(R.parent/'panel_g_deg_replay_20261122/deg_reference.npz');assert np.array_equal(sig[old['pair_id']],old['sig'])
 save(O/'REFERENCE_COMPLETE.json',dict(passed=True,pairs=4136,original_3561_truth_labels_identical=True,measured_cells_min=int(np.minimum(q.evaluation_cells,128).min()),pairs_below128=int((q.evaluation_cells<128).sum())));print('REFERENCE PASS',flush=True)
elif stage=='report':
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import FuncFormatter
 from matplotlib.patches import Patch
 alignment=pd.read_csv(O/'budget_alignment.csv');rows=[];paired=[];counts=[];cache={}
 def get(seed,method,budget):
  key=(seed,method,budget)
  if key not in cache:
   zs=[np.load(W/f'pred_s{seed}_{method}_{budget:06d}_{k}.npz') for k in range(4)];ids=np.concatenate([z['pair_id'] for z in zs]);assert np.array_equal(ids,np.arange(4136));v=np.concatenate([z['precision'] for z in zs]);cache[key]=v
   np.savez_compressed(O/f'deg_s{seed}_{method}_{budget:06d}.npz',pair_id=ids,precision=v,predicted_degs=np.concatenate([z['counts'] for z in zs]),intersection=np.concatenate([z['intersection'] for z in zs]),sig=np.concatenate([z['sig'] for z in zs]))
  return cache[key]
 methods=['random','iterative','badge','iterpert_fixed']
 for seed in range(3):
  for budget in [100000,200000,300000,400000,500000]:
   vals={}
   for m in methods:
    a=alignment[(alignment.seed==seed)&(alignment.method==m)&(alignment.added_cells==budget)].iloc[0];lo=int(a.lower);hi=int(a.upper);v=get(seed,m,lo);vals[m]=v if lo==hi else v+(get(seed,m,hi)-v)*(budget-lo)/(hi-lo)
   valid=np.logical_and.reduce([np.isfinite(vals[m]) for m in methods]);assert valid.any();counts.append(dict(seed=seed,added_cells=budget,eligible_evaluation_pairs=4136,finite_common_pairs=int(valid.sum()),excluded_undefined=int((~valid).sum())))
   for m in methods[1:]:
    delta=100*(vals[m][valid]-vals['random'][valid]);rows.append(dict(seed=seed,method=m,added_cells=budget,delta_precision_pp=float(delta.mean()),conditions=int(valid.sum())))
    paired.extend(dict(seed=seed,method=m,added_cells=budget,pair_id=int(j),precision=float(v),random_precision=float(r),delta_precision_pp=float(d)) for j,v,r,d in zip(np.flatnonzero(valid),vals[m][valid],vals['random'][valid],delta))
 seeds=pd.DataFrame(rows);stats=seeds.groupby(['method','added_cells']).delta_precision_pp.agg(mean='mean',sample_SD='std',n='count').reset_index();assert stats.n.eq(3).all();seeds.to_csv(O/'seed_means.csv',index=False);stats.to_csv(O/'mean_sd.csv',index=False);pd.DataFrame(counts).to_csv(O/'finite_pair_counts.csv',index=False);pd.DataFrame(paired).to_csv(O/'paired_conditions.csv',index=False)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADB5','axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig,ax=plt.subplots(figsize=(5.61,3));fig.subplots_adjust(left=.19,right=.98,bottom=.23,top=.81);styles=[('iterative','IMS','#0072B2'),('badge','BADGE','#E69F00'),('iterpert_fixed','Frozen ITERPERT','#009E73')]
 for i,(m,label,color) in enumerate(styles):
  a=stats[stats.method==m].sort_values('added_cells');xx=np.arange(5)+(i-1)*.23;ax.bar(xx,a['mean'],width=.21,color=color);ax.errorbar(xx,a['mean'],yerr=a.sample_SD,fmt='none',ecolor='#46515A',capsize=2,lw=.8)
 ax.axhline(0,color='#777777',lw=.65);ax.set_xticks(range(5),['100k','200k','300k','400k','500k']);ax.set_xlabel('Added cells',fontsize=12.5);ax.set_ylabel('DEG precision\n− Random',fontsize=12.5);ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f'{value:.1f}%'));fig.legend(handles=[Patch(facecolor=c,label=l) for m,l,c in styles],loc='upper center',bbox_to_anchor=(.57,.99),ncol=3,frameon=False,fontsize=9,handlelength=1.2,columnspacing=1)
 for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_G_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
 fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
 (O/'caption.txt').write_text('STATE DEG precision minus same-seed Random, in percentage points. Original definition restored: two-sided asymptotic Mann–Whitney with tie and continuity correction; BH q<0.05 and absolute mean log-expression difference>=0.1 over 1,977 genes. Precision is overlap of predicted and measured DEG sets divided by predicted DEG count; no top-k or sign filter. Compare 128 generated or first min(128,available) measured heldout cells against the same750 query controls for that cell line. All4136 measured pairs considered, including evaluation-only low-count pairs. Undefined precision excluded using common finite mask across all four methods within seed/budget. Budgets between complete batches interpolate per-pair precision. Bars mean of three paired seed differences; error bars sample SD. Seeds0–1CPU,seed2GPU. No training or prediction rerun.\n')
 save(O/'COMPLETE.json',dict(passed=True,model='STATE',seeds=[0,1,2],definition_restored=True,no_top_k=True,no_retraining=True,finite_pair_counts=counts,source_tasks_sha256=hashlib.sha256((H/'PANEL_G_ORIGINAL_TASKS.json').read_bytes()).hexdigest()));print('PANEL G COMPLETE',flush=True)
