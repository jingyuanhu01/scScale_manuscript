from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
OUT=Path(__file__).resolve().parent
R=OUT.parent/'umi_practical_confirmation_20261207_v1/results'
f=pd.read_csv(R/'DOGMA_per_depth_fits.csv');f=f[(f.method=='sqrt_normalized')&(f.retention>=.45)].sort_values('retention');assert len(f)==7
d=pd.read_csv(R/'DOGMA_learning_curves.csv');d=d[(d.method=='sqrt_normalized')&(d.retention>=.45)]
dense=pd.read_csv(OUT/'results/per_depth_fits.csv').sort_values('retention');assert len(dense)==12
bits='--bits' in sys.argv
if bits:
    for table in [f,dense]:
        for col in ['I_inf','I_inf_lo','I_inf_hi','C','K','K_lo','K_hi']: table[col]/=np.log(2)
    d['I_obs']/=np.log(2)
depths=f.retention.to_numpy();show=depths[np.round(np.linspace(0,len(depths)-1,6)).astype(int)]
colors=['#54278f','#807dba','#2b8cbe','#41b6c4','#2ca25f','#e6550d']
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':11,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(11.6,3.8))
handles=[];labels=[]
for dep,col in zip(show,colors):
    u=f[np.isclose(f.retention,dep)].iloc[0];z=d[np.isclose(d.retention,dep)].sort_values('n')
    n=np.geomspace(z.n.min(),z.n.max(),500)
    ax.plot(n,u.I_inf-u.C*np.log1p(u.A/n),'--',lw=1.4,color=col)
    ax.plot(z.n,z.I_obs,'o',ms=3.6,color=col,mew=0)
    handles.append(Line2D([0],[0],color=col,marker='o',ls='none',markersize=4))
    labels.append(f'{u.median_UMI/1000:.2f}k')
ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylabel('Information score');ax.set_title('Cell-number scaling')
ax.legend(handles,labels,title='UMIs/cell',ncol=2,frameon=False,loc='lower right',fontsize=9,title_fontsize=9,handlelength=1.2,columnspacing=.9)
for a,field,title,ylabel in zip([bx,cx],['I_inf','K'],['Information ceiling','Cell-number sensitivity'],[r'$I_\infty^n$',r'$K=C_1A_1$']):
    table=dense if field=='K' else f
    y=table[field].to_numpy()
    a.plot(table.median_UMI,y,color='#2768A2',lw=1.3)
    a.errorbar(table.median_UMI,y,yerr=[np.maximum(0,y-table[field+'_lo']),np.maximum(0,table[field+'_hi']-y)],fmt='o',ms=3.6 if field=='K' else 4,capsize=1.8 if field=='K' else 2.2,color='#2768A2')
    a.set_xlabel('UMIs per cell');a.set_ylabel(ylabel);a.set_title(title)
    a.xaxis.set_major_locator(MaxNLocator(4))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
for i,a in enumerate([ax,bx,cx]):
    a.spines[['top','right']].set_visible(False);a.text(-.16,1.05,chr(65+i),transform=a.transAxes,fontweight='bold',fontsize=13,va='bottom')
fig.tight_layout(pad=1.1,w_pad=1.4)
for ext in ['pdf','png','svg']:fig.savefig(OUT/f'Figure_S6_1_dense_{"bits" if bits else "nats"}.{ext}',dpi=300,bbox_inches='tight')
