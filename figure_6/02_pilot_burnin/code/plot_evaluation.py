from pathlib import Path
import json,pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;R=Path(json.loads((H/'MANIFEST.json').read_text())['output']);O=H/'evaluation';checks={'PRnet':None,'STATE':None};hist={n:pd.read_csv(R/n/'training.csv') for n in checks}
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');colors={'PRnet':'#2070b4','STATE':'#d05a26'}
for a,n in zip(ax[0],checks):
 h=hist[n];a.plot(h.epoch,h.loss,color=colors[n],lw=2);a.set(title=n+' training objective',xlabel='Epoch',ylabel='Gaussian NLL' if n=='PRnet' else 'Energy loss');a.grid(alpha=.2)
 if n=='PRnet':a.axvline(10.5,color='gray',ls='--',lw=1);a.text(.97,.94,'Learning rate ÷10 after epoch 10',ha='right',va='top',transform=a.transAxes,fontsize=9)
for n,h in hist.items():
 ax[1,0].plot(h.epoch,h.training_rmse,label=n,color=colors[n],lw=2)
 tail=h[h.epoch>=21];ax[1,1].plot(tail.epoch,tail.training_rmse,label=n,color=colors[n],lw=1.8,marker='.',ms=5)
for a,title in zip(ax[1],['Mean-expression training RMSE','Training RMSE: final 20 epochs']):a.set(title=title,xlabel='Epoch',ylabel='RMSE');a.grid(alpha=.2);a.legend(frameon=False)
fig.suptitle('Shared 153,338-cell pilot — training diagnostics\n40 epochs; in-sample curves, not held-out performance',fontsize=14)
fig.savefig(O/'training_curves.png',dpi=180);fig.savefig(O/'training_curves.pdf');plt.close(fig)

summary=pd.read_csv(O/'heldout_summary.csv')
fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained');overall=summary[summary.group=='all'].set_index('model').loc[['PRnet','STATE','Drug-agnostic','Zero-response']];labels=['PRnet','STATE','Drug-agnostic','Zero-response']
for ax,metric,title in zip(axes,['information_nats','response_rmse','signed_pearson'],['Information (nats) ↑','Response RMSE ↓','Signed Pearson ↑']):
 vals=overall[metric].to_numpy(dtype=float);ax.bar(np.arange(4),np.nan_to_num(vals),color=['#2070b4','#d05a26','#82978b','#b5b5b5']);ax.set_xticks(np.arange(4),labels,rotation=22,ha='right');ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 for i,v in enumerate(vals):ax.text(i,0 if np.isnan(v) else v,'undefined' if np.isnan(v) else f'{v:.4f}',ha='center',va='bottom',fontsize=9)
fig.suptitle('Locked held-out evaluation: 1,200 conditions / 300,000 cells\nEqual condition weights; 128 predictions per condition',fontsize=13);fig.savefig(O/'heldout_overview.png',dpi=180);fig.savefig(O/'heldout_overview.pdf');plt.close(fig)
