from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;C=json.loads((H/'MANIFEST.json').read_text());R=Path(C['output']);O=H/'results';O.mkdir(exist_ok=True)
rows=[];align=[]
for seed in C['seeds']:
 values={}
 for method in C['methods']:
  root=R/f'seed_{seed}'/'runs'/('STATE_'+method);assert json.loads((root/'DEG_COMPLETE.json').read_text())['passed'];zs=[np.load(p) for p in sorted(root.glob('deg_*.npz'))];cells=np.array([int(z['added_cells']) for z in zs]);ids=zs[0]['pair_id'];v=np.stack([z['deg_precision'] for z in zs]);assert all(np.array_equal(z['pair_id'],ids) for z in zs)
  values[method]={}
  for budget in C['budgets']:
   lo=np.searchsorted(cells,budget,'right')-1;hi=np.searchsorted(cells,budget,'left');assert lo>=0 and hi<len(cells)
   a=v[lo] if lo==hi else v[lo]+(v[hi]-v[lo])*(budget-cells[lo])/(cells[hi]-cells[lo]);values[method][budget]=a
   align.append(dict(seed=seed,method=method,added_cells=budget,lower=int(cells[lo]),upper=int(cells[hi]),interpolated=bool(lo!=hi)))
 for budget in C['budgets']:
  # A common finite set across all four methods keeps all bars comparable.
  valid=np.logical_and.reduce([np.isfinite(values[m][budget]) for m in C['methods']]);assert valid.any()
  for method in ['iterative','badge','iterpert_fixed']:
   for pair,x,r in zip(ids[valid],values[method][budget][valid],values['random'][budget][valid]):rows.append(dict(seed=seed,method=method,added_cells=budget,pair_id=int(pair),precision=float(x),random_precision=float(r),delta_precision_pp=float(100*(x-r))))
raw=pd.DataFrame(rows);raw.to_csv(O/'paired_conditions.csv',index=False);pd.DataFrame(align).to_csv(O/'budget_alignment.csv',index=False)
seedmeans=raw.groupby(['seed','method','added_cells']).agg(delta_precision_pp=('delta_precision_pp','mean'),conditions=('pair_id','count')).reset_index();seedmeans.to_csv(O/'seed_means.csv',index=False)
stats=seedmeans.groupby(['method','added_cells']).delta_precision_pp.agg(mean='mean',sample_SD='std',n='count').reset_index();assert stats.n.eq(3).all();stats.to_csv(O/'mean_sd.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#777777','axes.linewidth':.65,'axes.axisbelow':True})
fig=plt.figure(figsize=(5.61,3.0));ax=fig.add_axes([.18,.23,.77,.55])
for i,(m,n,c) in enumerate(zip(['iterative','badge','iterpert_fixed'],['IMS','BADGE','ITERPERT'],['#0072B2','#E69F00','#009E73'])):
 q=stats[stats.method.eq(m)].set_index('added_cells').loc[C['budgets']];x=np.arange(5)+(i-1)*.24;ax.bar(x,q['mean'],.21,color=c,alpha=.88,label=n,zorder=3);ax.errorbar(x,q['mean'],yerr=q.sample_SD,fmt='none',ecolor='#424A51',elinewidth=.65,capsize=1.35,capthick=.65,zorder=4)
ax.set_xlim(-.5,4.5);ax.set_xticks(range(5),[f'{b//1000}k' for b in C['budgets']]);ax.tick_params(length=2.3,pad=3,labelsize=10);ax.grid(axis='y',color='#ECEFF1',lw=.4);ax.axhline(0,color='#6D7C87',ls=(0,(3,2)),lw=.65);ax.set_xlabel('Added cells',fontsize=12.5,labelpad=4);ax.set_ylabel('DEG precision − Random\n(PP)',fontsize=12.5,labelpad=5);fig.legend(loc='upper center',bbox_to_anchor=(.56,.99),ncol=3,frameon=False,fontsize=10,handlelength=1.2,handletextpad=.45,columnspacing=1,borderpad=0)
fig.canvas.draw();renderer=fig.canvas.get_renderer()
for t in fig.findobj(match=matplotlib.text.Text):
 if not t.get_visible() or not t.get_text():continue
 b=t.get_window_extent(renderer);assert b.x0>=-.5 and b.y0>=-.5 and b.x1<=fig.bbox.width+.5 and b.y1<=fig.bbox.height+.5,(t.get_text(),b.extents)
for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_G_500k_3seeds.{ext}',dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=200,facecolor='white');plt.close(fig)
(O/'README.txt').write_text('STATE, current corrected 500k benchmark. IMS, BADGE, corrected frozen ITERPERT minus same-seed Random. Three seed means; sample SD error bars. Width5.61in, height3in.\nDEG: two-sided asymptotic Mann-Whitney with ties and continuity correction, BH q<0.05 and absolute mean log-expression difference>=0.1.128 generated versus750 controls; truth first128 of fixed250 heldout cells. All1977 genes.\nWhole batches preserved: per-condition precision interpolated between adjacent saved complete batches where target budgets are not exact; see budget_alignment.csv. Common finite conditions across all four methods within each seed and budget; undefined precision excluded, never set to zero. See seed_means.csv for counts.\nRecorded acquisition replay; every training loss checked and final model/optimizer/training RNG state required bitwise equal to original. Source checkpoints and per-cell predictions retained on lab scratch. No pilot retraining.\n')
(O/'COMPLETE.json').write_text(json.dumps(dict(passed=True,conditions_counts=seedmeans.conditions.unique().tolist(),seeds=[0,1,2],model='STATE',budgets=C['budgets'],width_inches=5.61,height_inches=3.,source=str(R),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.iterdir() if p.is_file() and p.name!='COMPLETE.json'}),indent=2))
print('PANEL G COMPLETE',O,flush=True)
