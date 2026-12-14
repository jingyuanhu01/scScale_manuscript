from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
CODE=Path(__file__).resolve().parent;R=CODE/'results'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':10,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(f,name):
    for ext in ['pdf','png','svg']:f.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(f)
def style(ax):
    ax.spines[['top','right']].set_visible(False)
def noise_axis(ax):
    ax.set_xscale('log');ax.set_xticks([1,2,4,8,16,32,64,128],['1','2','4','8','16','32','64','128']);ax.set_xlabel(r'Relative variance, $1+v/\tau$');style(ax)
d=pd.read_csv(R/'predicted_curves.csv');k=pd.read_csv(R/'predicted_sensitivity.csv');c=pd.read_csv(R/'predicted_ceiling.csv')
from predict import model,slope
cal=json.loads((R/'TRAIN_CALIBRATION.json').read_text())
tau=cal['tau'];ss=np.array(cal['signal_variances']);theta=np.array(cal['theta_Y']);p=cal['p'];q0=ss/tau
smooth_n=np.geomspace(d.n.min(),d.n.max(),600);smooth_x=np.geomspace(1,1+k.m.max(),500)
tail_n=np.sort(d.loc[d.n>=8000,'n'].unique())

indices=[0,2,4,7,9,10];colors=['#e6550d','#2ca25f','#41b6c4','#2b8cbe','#807dba','#54278f']
fig,axs=plt.subplots(2,2,figsize=(8.9,6.0))
for i,mode in enumerate(['matched','train_only']):
    ax=axs[0,i]
    for j,col in zip(indices,colors):
        z=d[(d['mode']==mode)&(d.noise_index==j)].sort_values('n')
        q=ss/(tau+z.v.iloc[0]);qy=q if mode=='matched' else q0
        pred,_=model(smooth_n,q,qy,theta,p)
        ax.plot(smooth_n,pred/np.log(2),ls='--',lw=1.25,color=col)
        ax.plot(z.n,z.I_obs,'o',ms=3.2,color=col,mew=0)
    ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylabel('Information score');ax.set_ylim(-.2,6.0);ax.set_title(['Training and test noise','Training noise only'][i]);style(ax)
axs[0,0].legend([Line2D([0],[0],color='#444444',ls='--',lw=1.4),Line2D([0],[0],color='#444444',marker='o',ls='none',ms=4)],['RMT prediction','Data'],frameon=False,fontsize=8,loc='lower right',handlelength=1.5)
labels=[f'{1+k.loc[k.noise_index==j,"m"].iloc[0]:g}' for j in indices]
axs[0,1].legend([Line2D([0],[0],color=col,marker='o',ls='none',markersize=4) for col in colors],labels,title='Relative variance',ncol=3,loc='lower right',fontsize=8,title_fontsize=8,frameon=False,handlelength=1.4,columnspacing=.7)
ax=axs[1,0]
for mode,col,lab in [('matched','#2768A2','Training and test noise'),('train_only','#D07926','Training noise only')]:
    z=c[c['mode']==mode].sort_values('noise_index')
    q=ss[None,:]/(tau*smooth_x[:,None]) if mode=='matched' else np.broadcast_to(q0,(len(smooth_x),len(q0)))
    ceiling=-.5*np.log2(1-theta[None,:]*q/(1+q)).sum(1)
    ax.plot(smooth_x,ceiling,'--',color=col,lw=1.5,label=lab)
    ax.errorbar(1+z.m,z.I_obs_max_n,yerr=[np.maximum(0,z.I_obs_max_n-z.ci_low),np.maximum(0,z.ci_high-z.I_obs_max_n)],fmt='o',ms=3.6,capsize=2,color=col,elinewidth=1.0)
noise_axis(ax);ax.set_ylabel('Information score');ax.set_title('Information ceiling');ax.legend(frameon=False,fontsize=8,loc='lower left')
ax=axs[1,1]
ks=[]
for xx in smooth_x:
    q=ss/(tau*xx);yy,_=model(tail_n,q,q,theta,p);ks.append(slope(tail_n,yy)/np.log(2))
ax.plot(smooth_x,ks,'--',color='#555555',lw=1.5,label='RMT prediction')
ax.errorbar(1+k.m,k.K_obs,yerr=[np.maximum(0,k.K_obs-k.ci_low),np.maximum(0,k.ci_high-k.K_obs)],fmt='o',ms=4,capsize=2.5,elinewidth=1.2,color='#2768A2',label='Data')
ax.axhline(0,ls=':',lw=.8,color='#aaa');noise_axis(ax);ax.set_ylabel(r'Sensitivity, $\widehat K$');ax.set_title('Cell-number sensitivity');ax.legend(frameon=False,fontsize=8,loc='upper left')
for i,ax in enumerate(axs.flat):ax.text(-.15,1.06,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom')
fig.tight_layout(pad=1.2,h_pad=1.6);save(fig,'RMT_prediction_real_PBMC')
# All 11 levels, residuals vs n (do not conceal small-n mismatch).
fig,axs=plt.subplots(2,2,figsize=(8.9,6.0));cols=plt.cm.viridis(np.linspace(.08,.9,11))
for i,mode in enumerate(['matched','train_only']):
    ax=axs[0,i];ra=axs[1,i]
    for j,col in enumerate(cols):
        z=d[(d['mode']==mode)&(d.noise_index==j)].sort_values('n')
        ax.plot(z.n,z.I_RMT,'--',lw=1.0,color=col);ax.plot(z.n,z.I_obs,'o',ms=2.3,color=col)
        ra.plot(z.n,z.I_RMT-z.I_obs,'o-',ms=2.3,lw=.9,color=col,label=f'{1+z.m.iloc[0]:g}')
    for a in [ax,ra]:a.set_xscale('log');a.set_xlabel('Training cells');style(a)
    ax.set_title(['Training and test noise','Training noise only'][i]);ax.set_ylabel('Information score')
    ra.axhline(0,ls=':',lw=.8,color='#888');ra.set_ylabel('Prediction minus observation')
ra.legend(frameon=False,fontsize=7,ncol=2,loc='lower right',title='Relative variance');fig.tight_layout();save(fig,'All_RMT_curve_predictions')
