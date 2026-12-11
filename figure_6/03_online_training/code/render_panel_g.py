from pathlib import Path
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
H=Path(__file__).resolve().parent
O=H/'panel_g_original'
stats=pd.read_csv(O/'mean_sd.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A4ADB5','axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(5.61,3));fig.subplots_adjust(left=.19,right=.98,bottom=.23,top=.81);styles=[('iterative','IMS','#0072B2'),('badge','BADGE','#E69F00'),('iterpert_fixed','Frozen ITERPERT','#009E73')]
for i,(m,label,color) in enumerate(styles):
 a=stats[stats.method==m].sort_values('added_cells');xx=np.arange(5)+(i-1)*.23;ax.bar(xx,a['mean'],width=.21,color=color);ax.errorbar(xx,a['mean'],yerr=a.sample_SD,fmt='none',ecolor='#46515A',capsize=2,lw=.8)
ax.axhline(0,color='#777777',lw=.65);ax.set_xticks(range(5),['100k','200k','300k','400k','500k']);ax.set_xlabel('Added cells',fontsize=12.5);ax.set_ylabel('DEG precision\n− Random',fontsize=12.5);ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f'{value:.1f}%'));fig.legend(handles=[Patch(facecolor=c,label=l) for m,l,c in styles],loc='upper center',bbox_to_anchor=(.57,.99),ncol=3,frameon=False,fontsize=9,handlelength=1.2,columnspacing=1)
for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_G_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
