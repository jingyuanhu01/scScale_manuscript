from pathlib import Path
import json,hashlib,os
os.environ.setdefault('MPLCONFIGDIR','/tmp/identity_panel_b_mpl')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
H=Path(__file__).resolve().parent;S=H/'results';O=H/'panel_b';O.mkdir(exist_ok=True)
done=json.loads((H/'COMPARISON_COMPLETE.json').read_text());assert done['passed'] and done['runs']==24
raw=pd.read_csv(S/'curves_all.csv');data=raw[raw.group.eq('all')].copy();smooth=pd.read_csv(S/'smoothed_curve_grid.csv')
assert data.groupby(['model','method','seed']).ngroups==24
assert data.pairs.eq(4136).all() and data.valid_information_pairs.eq(4136).all()
assert not data.duplicated(['model','method','seed','added_cells']).any()
methods=[('iterative','IMS','#0072B2'),('random','Random','#777777'),('badge','BADGE','#E69F00'),('iterpert_fixed','Frozen ITERPERT','#009E73')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':10,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADB5','axes.linewidth':.6,'grid.color':'#E7ECF1','grid.linewidth':.45,'axes.axisbelow':True,'svg.fonttype':'none','pdf.fonttype':42})
fig,axes=plt.subplots(2,3,figsize=(10.2,5.2));fig.subplots_adjust(left=.09,right=.985,bottom=.12,top=.97,wspace=.4,hspace=.52)
summary=[];audits=[];endrows=[]
for row,model in enumerate(['PRnet','STATE']):
 for method,label,color in methods:
  qs=[data[(data.model==model)&(data.method==method)&(data.seed==seed)].sort_values('added_cells') for seed in range(3)]
  union=np.unique(np.concatenate([q.added_cells.to_numpy() for q in qs]));grid=np.arange(0,500001,1000)
  scores=[];rmses=[];rates=[]
  for seed,q in enumerate(qs):
   x=q.added_cells.to_numpy();y=q.information_nats.to_numpy()
   assert x[0]==0 and x[-1]==500000 and (np.diff(x)>0).all()
   assert np.isfinite(q[['information_nats','rmse']]).all().all()
   scores.append(np.interp(union,x,y));rmses.append(np.interp(union,x,q.rmse))
   z=smooth[(smooth.model==model)&(smooth.method==method)&(smooth.seed==seed)].sort_values('added_cells');assert np.array_equal(z.added_cells,grid)
   derived=[]
   for t in grid:
    d=(x-t)/50000;sel=abs(d)<1;assert sel.sum()>=5
    xx=(x[sel]-t)/1000;w=(1-abs(d[sel])**3)**3;X=np.c_[np.ones(len(xx)),xx,xx*xx]
    derived.append(np.linalg.lstsq(X*np.sqrt(w[:,None]),y[sel]*np.sqrt(w),rcond=None)[0][1])
   assert np.allclose(derived,z.information_derivative,rtol=1e-8,atol=1e-12)
   rates.append(np.array(derived)*10)
   audits.append(dict(model=model,method=method,seed=seed,points=len(q),endpoint=500000,derivative_verified=True))
   endrows.append(dict(model=model,method=method,seed=seed,information_nats=y[-1],rmse=q.rmse.iloc[-1]))
  for col,metric,xx,values in [(0,'information_nats',union,scores),(1,'information_nats_per_10000_cells',grid,rates),(2,'rmse',union,rmses)]:
   v=np.asarray(values);mean=v.mean(0);sd=v.std(0,ddof=1)
   axes[row,col].plot(xx/1000,mean,color=color,lw=1.15,label=label,zorder=4 if method=='iterative' else 3)
   summary.extend(dict(model=model,method=method,metric=metric,added_cells=int(t),mean=float(m),sd=float(s),n_seeds=3) for t,m,s in zip(xx,mean,sd))
 for col,ax in enumerate(axes[row]):
  ax.set_xlim(0,500);ax.set_xticks(np.arange(0,501,100),['0','100k','200k','300k','400k','500k']);ax.set_xlabel('Added cells');ax.grid(False);ax.tick_params(length=2.5,width=.6,pad=3);ax.yaxis.set_major_locator(MaxNLocator(5))
  ax.set_ylabel(['Information','Growth rate','RMSE'][col])
  if col==0:ax.set_ylim(bottom=0);ax.text(-.28,.5,model,rotation=90,ha='center',va='center',transform=ax.transAxes,weight='bold',size=10)
  if col==1:ax.axhline(0,color='#A4ADB5',lw=.5)
axes[0,0].legend(loc='lower right',frameon=False,fontsize=6.6,handlelength=1.7,labelspacing=.23)
fig.canvas.draw()
for ext in ['png','pdf','svg']:fig.savefig(O/('Figure_B_identity_holdout_500k.'+ext),dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=160,facecolor='white');plt.close(fig)
pd.DataFrame(summary).to_csv(O/'plotted_mean_sd.csv',index=False);pd.DataFrame(endrows).to_csv(O/'endpoints.csv',index=False)
audit={'source_sha256':{str(p.relative_to(H)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [S/'curves_all.csv',S/'smoothed_curve_grid.csv',H/'COMPARISON_COMPLETE.json']},'curves':audits,'evaluation':'All 4136 measured combinations, including 575 raw combinations below acquisition eligibility threshold. All 4136 have finite information scores at every plotted budget.','aggregation':'Equal-pair average information; RMSE=sqrt(mean pair MSE). Mean across three seeds after linear interpolation onto union of observed budgets; no extrapolation.','uncertainty':'Mean curves only, consistent with prior Panel B. Sample SD saved in plotted_mean_sd.csv; not a confidence interval.','derivative':'Pre-specified local quadratic fit to actual per-seed observations, tricube weights with 50k half-window, minimum 5 observations. Slope evaluated every 1k and converted to nats/10k added cells. One-sided window near boundaries.','backend':'Seeds 0–1 CPU; seed 2 GPU; replicate variation includes backend differences.','claims':'Adaptation identity holdout; evaluation uses control inputs. Not a never-seen-in-pretraining claim.'}
(O/'figure_audit.json').write_text(json.dumps(audit,indent=2))
(O/'caption.txt').write_text('Panel B. Performance during identity-heldout acquisition. PRnet (top) and STATE (bottom) start from a pilot of 153,338 treated cells and acquire 500,000 additional cells using IMS, Random, BADGE, or frozen ITERPERT. Curves show means of seeds 0, 1 and 2 across the fixed full panel of 4,136 measured drug–cell-line combinations (1,977 genes), including low-cell-count evaluation-only combinations. Left: absolute correlation-derived information proxy, averaged equally across combinations. Center: derivative of locally smoothed per-seed information curves (quadratic tricube regression, 50k-cell half-window), in nats per 10,000 added cells. Right: root mean squared error of predicted versus measured mean expression. Ten cell-line and ten drug parent identities remain excluded from pilot and online adaptation; evaluation is control-conditioned. Seeds 0–1 run on CPU and seed 2 on GPU. Lines show means only; sample SD is supplied separately.\n')
print(O,flush=True)
