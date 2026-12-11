from pathlib import Path
import os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/identity_fg_mpl')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
H=Path(__file__).resolve().parent;src=H/'results/curves_all.csv';df=pd.read_csv(src);df=df[df.group=='all'];assert df.pairs.eq(4136).all();done=json.loads((H/'COMPARISON_COMPLETE.json').read_text());assert done['passed'] and done['runs']==24
methods=[('iterative','IMS','#0072B2'),('random','Random','#777777'),('badge','BADGE','#E69F00'),('iterpert_fixed','Frozen ITERPERT','#009E73')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADB5','axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
O=H/'panel_f';O.mkdir(exist_ok=True);rows=[]
for model in ['PRnet','STATE']:
 for method,label,color in methods:
  for seed in range(3):
   q=df[(df.model==model)&(df.method==method)&(df.seed==seed)].sort_values('added_cells').reset_index(drop=True)
   assert q.added_cells.iloc[0]==0 and q.added_cells.iloc[-1]==500000 and np.isfinite(q.information_nats).all()
   hits=np.flatnonzero(q.information_nats.to_numpy()>=.10);assert len(hits)>0;idx=int(hits[0]);assert idx>0
   rows.append(dict(model=model,method=method,seed=seed,required_added_cells=int(q.added_cells.iloc[idx]),previous_added_cells=int(q.added_cells.iloc[idx-1]),score=float(q.information_nats.iloc[idx]),previous_score=float(q.information_nats.iloc[idx-1]),final_score=float(q.information_nats.iloc[-1])))
t=pd.DataFrame(rows);assert t.final_score.ge(.1).all();stats=t.groupby(['model','method']).required_added_cells.agg(['mean','std','count']).reset_index();t.to_csv(O/'threshold_crossings.csv',index=False);stats.to_csv(O/'mean_sd.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(5.61,3.8),sharey=True);fig.subplots_adjust(left=.16,right=.98,bottom=.32,top=.88,wspace=.22)
ymax=float((stats['mean']+stats['std']).max()/1000)*1.12
for ax,model in zip(axes,['PRnet','STATE']):
 for i,(method,label,color) in enumerate(methods):
  r=stats[(stats.model==model)&(stats.method==method)].iloc[0];ax.bar(i,r['mean']/1000,width=.68,color=color);ax.errorbar(i,r['mean']/1000,yerr=r['std']/1000,fmt='none',ecolor='#46515A',capsize=3,lw=1)
 ax.set_title(model,fontsize=12);ax.set_xticks(range(4),[m[1] for m in methods],rotation=45,ha='right',fontsize=9);ax.set_ylim(0,ymax);ax.set_xlim(-.6,3.6);ticks=np.arange(0,ymax,50000/1000);ax.set_yticks(ticks,[f'{v:g}k' if v else '0' for v in ticks]);ax.tick_params(axis='x',length=0)
axes[0].set_ylabel('Added cells required',fontsize=11)
for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_F_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
(O/'caption.txt').write_text('Panel F. Added cells to first observed absolute information proxy >=0.10, evaluated over all 4,136 measured combinations. Same threshold as the previous panel; originally exploratory, not a preregistered target. No interpolation or smoothing. Bars: mean of three seeds; error bars: sample SD. All 24 runs reach the target. Seeds 0–1 CPU, seed 2 GPU.\n')
(O/'audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'target':.1,'rule':'first observed crossing','all_24_reached':True,'seeds':[0,1,2],'error_bars':'sample SD'},indent=2))
O=H/'panel_g';O.mkdir(exist_ok=True);rows=[];align=[];budgets=[100000,200000,300000,400000,500000]
for seed in range(3):
 vals={}
 for method,label,color in methods:
  q=df[(df.model=='STATE')&(df.method==method)&(df.seed==seed)].sort_values('added_cells');x=q.added_cells.to_numpy();y=q.deg_precision50.to_numpy();assert np.isfinite(y).all() and ((y>=0)&(y<=1)).all();assert x[0]==0 and x[-1]==500000
  vals[method]=np.interp(budgets,x,y)
  for budget in budgets:
   lo=x[x<=budget][-1];hi=x[x>=budget][0];align.append(dict(seed=seed,method=method,added_cells=budget,lower_budget=int(lo),upper_budget=int(hi),interpolated=bool(lo!=hi)))
 for method,label,color in methods:
  if method=='random':continue
  for budget,v,baseline in zip(budgets,vals[method],vals['random']):rows.append(dict(seed=seed,method=method,added_cells=budget,precision50=float(v),random_precision50=float(baseline),delta_precision_pp=float((v-baseline)*100),pairs=4136))
t=pd.DataFrame(rows);stats=t.groupby(['method','added_cells']).delta_precision_pp.agg(['mean','std','count']).reset_index();assert stats['count'].eq(3).all();t.to_csv(O/'seed_means.csv',index=False);stats.to_csv(O/'mean_sd.csv',index=False);pd.DataFrame(align).to_csv(O/'budget_alignment.csv',index=False)
fig,ax=plt.subplots(figsize=(5.61,3));fig.subplots_adjust(left=.19,right=.98,bottom=.23,top=.81);m=[v for v in methods if v[0]!='random'];x=np.arange(5)
for i,(method,label,color) in enumerate(m):
 q=stats[stats.method==method].sort_values('added_cells');assert q.added_cells.tolist()==budgets;ax.bar(x+(i-1)*.23,q['mean'],width=.21,color=color,label=label);ax.errorbar(x+(i-1)*.23,q['mean'],yerr=q['std'],fmt='none',ecolor='#46515A',capsize=2,lw=.8)
ax.axhline(0,color='#777777',lw=.65);ax.set_xticks(x,['100k','200k','300k','400k','500k']);ax.set_xlabel('Added cells',fontsize=12.5);ax.set_ylabel('DEG precision@50\n− Random (pp)',fontsize=12.5);ax.tick_params(labelsize=10)
fig.legend(handles=[Patch(facecolor=color,label=label) for method,label,color in m],loc='upper center',bbox_to_anchor=(.57,.99),ncol=3,frameon=False,fontsize=9,handlelength=1.2,columnspacing=1)
for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_G_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
(O/'caption.txt').write_text('Panel G. STATE DEG precision@50 improvement over same-seed Random, in percentage points, across all 4,136 measured combinations. Reference DEGs: two-sided Welch test with BH q<0.05 over 1,977 genes using measured treatment and independent control references. Predictions rank genes by absolute mean-expression effect; a top-50 gene counts as correct if reference-significant with matching direction. This restart metric differs from the old Mann–Whitney predicted-DEG set precision; values are not directly comparable. Budgets between saved complete batches use linear interpolation of precision, never training interpolation or imputation of missing references. Bars: mean paired difference over seeds 0,1,2; error bars: sample SD. Seeds 0–1 CPU, seed 2 GPU.\n')
(O/'audit.json').write_text(json.dumps({'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'model':'STATE','pairs':4136,'seeds':[0,1,2],'metric':'predefined signed DEG precision@50','baseline':'same-seed Random','units':'percentage points, 100*(method-random)','error_bars':'sample SD of three paired seed differences','budgets':budgets,'missing_pairs':0,'interpolation':'linear between observed complete batches'},indent=2));print('F',stats.shape,'G COMPLETE',flush=True)
