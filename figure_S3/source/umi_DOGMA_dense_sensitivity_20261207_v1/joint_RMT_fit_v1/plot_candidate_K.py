from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
F=Path(__file__).resolve().parent;D=F.parent;R=D.parent/'umi_practical_confirmation_20261207_v1/results'
f=pd.read_csv(R/'DOGMA_per_depth_fits.csv');f=f[(f.method=='sqrt_normalized')&(f.retention>=.45)].sort_values('retention')
d=pd.read_csv(R/'DOGMA_learning_curves.csv');d=d[(d.method=='sqrt_normalized')&(d.retention>=.45)]
dense=pd.read_csv(D/'results/per_depth_fits.csv').sort_values('retention')
assert len(dense)==12
B=next(r for r in json.loads((F/'marginal_fit_results.json').read_text()) if r['type']=='B_D0')
C=next(r for r in json.loads((F/'calibrated_fits.json').read_text()) if r['model']=='factor_affine' and r['target']=='K')
J=next(r for r in json.loads((F/'explore_fit_results.json').read_text()) if r['type']=='factor_affine' and r['weight']=='ci')
p=1902
def Bfit(u):
    ceiling,c,a=B['positive_parameters'];return ceiling-c*np.log1p(a/(u/B['U0']))
def Cfit(u):
    t=(u-C['U_min'])/(C['U_max']-C['U_min']);q=np.array(C['q_min'])[None,:]+t[:,None]*(np.array(C['q_native'])-np.array(C['q_min']))[None,:]
    th=np.array(C['theta']);return .5*np.sum(p*th/(q*(1+(1-th)*q)),axis=1)
def joint(u):
    t=(u-C['U_min'])/(C['U_max']-C['U_min']);q=np.array(J['q_low'])[None,:]+t[:,None]*(np.array(J['q_native'])-np.array(J['q_low']))[None,:]
    th=np.array(J['theta'])
    return -.5*np.log1p(-th*q/(1+q)).sum(1),.5*np.sum(p*th/(q*(1+(1-th)*q)),axis=1)
bits='--bits' in sys.argv;scale=1/np.log(2) if bits else 1.
depths=f.retention.to_numpy();show=depths[np.round(np.linspace(0,len(depths)-1,6)).astype(int)]
colors=['#54278f','#807dba','#2b8cbe','#41b6c4','#2ca25f','#e6550d']
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':11,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(11.6,3.8))
handles=[];labels=[]
for dep,col in zip(show,colors):
    u=f[np.isclose(f.retention,dep)].iloc[0];z=d[np.isclose(d.retention,dep)].sort_values('n')
    n=np.geomspace(z.n.min(),z.n.max(),500)
    ax.plot(n,scale*(u.I_inf-u.C*np.log1p(u.A/n)),'--',lw=1.4,color=col)
    ax.plot(z.n,scale*z.I_obs,'o',ms=3.6,color=col,mew=0)
    handles.append(Line2D([0],[0],color=col,marker='o',ls='none',markersize=4))
    labels.append(f'{u.median_UMI/1000:.2f}k')
ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylabel('Information score');ax.set_title('Cell-number scaling')
ax.legend(handles,labels,title='UMIs/cell',ncol=2,frameon=False,loc='lower right',fontsize=9,title_fontsize=9,handlelength=1.2,columnspacing=.9)
u=np.linspace(dense.median_UMI.min(),dense.median_UMI.max(),500)
for a,field,title,ylabel,fn in zip([bx,cx],['I_inf','K'],['Information ceiling','Cell-number sensitivity'],[r'$I_\infty^n$',r'$K$'],[Bfit,Cfit]):
    y=dense[field].to_numpy()
    a.plot(u,scale*fn(u),'--',lw=1.5,color='#555',label='RMT fit')
    a.errorbar(dense.median_UMI,scale*y,yerr=scale*np.array([np.maximum(0,y-dense[field+'_lo']),np.maximum(0,dense[field+'_hi']-y)]),fmt='o',ms=3.6,capsize=1.8,color='#2768A2')
    a.set_xlabel('UMIs per cell');a.set_ylabel(ylabel);a.set_title(title)
    a.xaxis.set_major_locator(MaxNLocator(4));a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k'))
for i,a in enumerate([ax,bx,cx]):
    a.spines[['top','right']].set_visible(False);a.text(-.16,1.05,chr(65+i),transform=a.transAxes,fontweight='bold',fontsize=13,va='bottom')
fig.tight_layout(pad=1.1,w_pad=1.4)
for ext in ['pdf','png','svg']:fig.savefig(F/f'Figure1_separate_RMT_fits_K_{"bits" if bits else "nats"}.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
print('Saved Figure 1 with K-only sensitivity label')
