from pathlib import Path
import os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/identity_de_mpl')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/H.name
q=pd.read_csv(H/'conditions.csv').sort_values('pair_id');assert np.array_equal(q.pair_id,np.arange(4136))
split=json.loads((H/'SPLIT_MANIFEST.json').read_text());pl=q.cell_name.isin(split['pilot_treated_lines']).to_numpy();pdg=q.drug.isin(split['pilot_treated_drugs']).to_numpy()
groups=[('oldxold','Pilot-treated line + pilot drug','#5F91B7',pl&pdg),('oldxnew','Pilot-treated line + non-pilot drug','#78B8C4',pl&~pdg),('newxold','Non-pilot-treated line + pilot drug','#D9B65F',~pl&pdg),('newxnew','Non-pilot-treated line + non-pilot drug','#CB8B7C',~pl&~pdg)]
assert np.all(sum(g[3].astype(int) for g in groups)==1)
rows=[];errors=[];hashes={};ref=pd.read_csv(H/'results/curves_all.csv');ref=ref[(ref.model=='PRnet')&(ref.method=='iterative')&(ref.group=='all')]
for seed in range(3):
 run=R/'runs'/f'seed_{seed}'/'PRnet_iterative';done=json.loads((run/'COMPLETE.json').read_text());assert done['passed'] and done['updates']==40000
 with np.load(run/'means_000000.npz') as zz:base=zz['information'].astype(float)
 rr=ref[ref.seed==seed].set_index('added_cells');rerror=0
 for f in sorted(run.glob('means_*.npz')):
  budget=int(f.stem.split('_')[-1])
  with np.load(f) as zz:info=zz['information'].astype(float);mse=zz['mse'].astype(float);assert np.array_equal(zz['pair_id'],q.pair_id)
  assert np.isfinite(info).all() and np.isfinite(mse).all()
  totalgain=(info-base).mean();totalrmse=np.sqrt(mse.mean());parts=[];ms=[]
  for key,label,color,mask in groups:
   n=int(mask.sum());gain=(info[mask]-base[mask]).sum()/4136;rmse=np.sqrt(mse[mask].mean());parts.append(gain);ms.append(rmse**2*n/4136)
   rows.append(dict(seed=seed,added_cells=budget,group=key,pairs=n,gain=float(gain),rmse=float(rmse)))
  assert abs(sum(parts)-totalgain)<1e-12 and abs(np.sqrt(sum(ms))-totalrmse)<1e-12
  rerror=max(rerror,abs(totalgain-(rr.loc[budget,'information_nats']-rr.loc[0,'information_nats'])),abs(totalrmse-rr.loc[budget,'rmse']))
  rows.append(dict(seed=seed,added_cells=budget,group='total',pairs=4136,gain=float(totalgain),rmse=float(totalrmse)))
 assert rerror<1e-7;errors.append(rerror);hashes[str(run/'COMPLETE.json')]=hashlib.sha256((run/'COMPLETE.json').read_bytes()).hexdigest();print('SEED',seed,'verified',flush=True)
a=pd.DataFrame(rows);counts={g[0]:int(g[3].sum()) for g in groups};assert sum(counts.values())==4136
for seed in [1,2]:assert np.array_equal(a[(a.seed==0)&(a.group=='total')].added_cells,a[(a.seed==seed)&(a.group=='total')].added_cells)
mean=a.groupby(['added_cells','group'])[['gain','rmse']].mean().reset_index();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADB5','axes.linewidth':.6,'svg.fonttype':'none','pdf.fonttype':42})
for panel,metric in [('d','gain'),('e','rmse')]:
 O=H/('panel_'+panel);O.mkdir(exist_ok=True);table=mean.pivot(index='added_cells',columns='group',values=metric).reset_index();x=table.added_cells.to_numpy()/1000
 fig,ax=plt.subplots(figsize=(5.61,3.0));fig.subplots_adjust(left=.18,right=.96,bottom=.23,top=.97)
 if panel=='d':
  pos=np.zeros(len(x));neg=pos.copy()
  for key,label,color,mask in groups:
   y=table[key].to_numpy();yp=np.maximum(y,0);yn=np.minimum(y,0);ax.fill_between(x,pos,pos+yp,color=color,lw=0);ax.fill_between(x,neg,neg+yn,color=color,lw=0);pos+=yp;neg+=yn
  assert np.allclose(table[[g[0] for g in groups]].sum(axis=1),table.total,atol=1e-12)
  ax.plot(x,table.total,color='#333333',lw=1.05);ax.axhline(0,color='#A4ADB5',lw=.6)
 else:
  for key,label,color,mask in groups:ax.plot(x,table[key],color=color,lw=1.2)
  ax.plot(x,table.total,color='#333333',lw=1.3,ls=(0,(4,3)));ax.set_ylim(bottom=0)
 ax.set_xlim(0,500);ax.set_xticks(range(0,501,100),['0','100k','200k','300k','400k','500k']);ax.set_xlabel('Added cells');ax.set_ylabel('Information gain' if panel=='d' else 'RMSE');ax.tick_params(length=3,width=.6,labelsize=11.25)
 for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_{panel.upper()}_PRnet_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
 fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
 table.to_csv(O/'plotted_mean_curves.csv',index=False);a.to_csv(O/'per_seed_group_curves.csv',index=False)
 audit={'model':'PRnet','method':'IMS','seeds':[0,1,2],'groups':'Fixed by treated pilot membership (4 lines, 36 drugs), not dynamic seen/unseen exposure. PRnet pilot controls additionally exposed 20 lines; non-pilot-treated does not mean unseen.','group_counts':counts,'all_pairs':4136,'source_complete_hashes':hashes,'reconstruction':'Per-seed weighted gains sum to full-panel gain; weighted group MSE reconstructs full-panel RMSE. Mean of per-seed RMSE, not RMSE of mean prediction.','max_difference_vs_panel_B_source':max(errors),'baseline':'Each seed own pilot prediction','backend':'Seeds 0–1 CPU; seed 2 GPU','smoothing':False,'bands':False,'heldout':'Held-out pairs included; no acquisition eligibility filter applied.'}
 (O/'audit.json').write_text(json.dumps(audit,indent=2));(O/'caption.txt').write_text(f'Panel {panel.upper()}. PRnet–IMS '+('information gain contributions weighted by each fixed group\'s share of all 4,136 measured combinations.' if panel=='d' else 'RMSE within each fixed pilot-defined group, with dashed total across all 4,136 measured combinations.')+' Mean of three seeds. Groups refer to treated pilot membership, not current training exposure. Non-pilot-treated lines include pilot control-exposed lines; non-pilot groups include both subsequently acquired and held-out identities. Seeds 0–1 CPU, seed 2 GPU.\n')
O=H/'shared_legend_de';O.mkdir(exist_ok=True);fig=plt.figure(figsize=(11.22,.85));handles=[Patch(facecolor=g[2],label=g[1]) for g in groups]+[Line2D([0],[0],color='#333333',label='Total')];fig.legend(handles=handles,loc='center',ncol=2,frameon=False,fontsize=10)
for ext in ['png','pdf','svg']:fig.savefig(O/('Legend_DE.'+ext),dpi=300,facecolor='white')
fig.savefig(O/'preview.png',dpi=160,facecolor='white');print('DONE',counts,flush=True)
