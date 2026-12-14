from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent;CODE=OUT.parent/'rmt_real_gaussian_prediction_20261206_v1/simplified_matched_one_row';R=CODE.parent/'results'
sys.path.insert(0,str(CODE.parent));from predict import model,slope
c=json.loads((R/'TRAIN_CALIBRATION.json').read_text());tau=c['tau'];ss=np.array(c['signal_variances']);theta=np.array(c['theta_Y']);p=c['p']
d=pd.read_csv(R/'predicted_curves.csv');d=d[d['mode']=='matched'];k=pd.read_csv(R/'predicted_sensitivity.csv');z=pd.read_csv(R/'predicted_ceiling.csv');z=z[z['mode']=='matched']
d['I_obs']*=np.log(2)
z[['I_obs_max_n','ci_low','ci_high']]*=np.log(2)
k[['K_obs','ci_low','ci_high']]*=np.log(2)
idx=[4,6,7,8,9,10];colors=['#e6550d','#2ca25f','#41b6c4','#2b8cbe','#807dba','#54278f']
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':11,'pdf.fonttype':42,'svg.fonttype':'none'})
fig, (ax,bx,cx)=plt.subplots(1,3,figsize=(11.6,3.8))
ng=np.geomspace(d.n.min(),d.n.max(),600);xx=np.geomspace(1,1+k.m.max(),500)
for j,col in zip(idx,colors):
    w=d[d.noise_index==j].sort_values('n');q=ss/(tau+w.v.iloc[0]);v,_=model(ng,q,q,theta,p)
    ax.plot(ng,v,'--',lw=1.4,color=col)
    ax.plot(w.n,w.I_obs,'o',ms=3.6,color=col,mew=0)
ax.set_xscale('log');ax.set_ylim(-.2*np.log(2),6*np.log(2));ax.set_xlabel('Training cells');ax.set_ylabel('Information score');ax.set_title('Cell-number scaling')
l=ax.legend([Line2D([0],[0],color=col,marker='o',ls='none',markersize=4) for col in colors],[f'{1+k.loc[k.noise_index==j,"m"].iloc[0]:g}×' for j in idx],title='Relative noise variance',ncol=3,frameon=False,loc='lower right',fontsize=9,title_fontsize=9,handlelength=1.2,columnspacing=.9)

q=ss[None,:]/(tau*xx[:,None]);ceiling=-.5*np.log(1-theta[None,:]*q/(1+q)).sum(1)
bx.plot(xx,ceiling,'--',color='#555',lw=1.5)
bx.errorbar(1+z.m,z.I_obs_max_n,yerr=[np.maximum(0,z.I_obs_max_n-z.ci_low),np.maximum(0,z.ci_high-z.I_obs_max_n)],fmt='o',ms=4,capsize=2.2,color='#2768A2')
bx.set_ylabel('Information score');bx.set_title('Information ceiling')
n=np.sort(d.loc[d.n>=8000,'n'].unique());ks=[]
for x in xx:
    q=ss/(tau*x);v,_=model(n,q,q,theta,p);ks.append(slope(n,v))
cx.plot(xx,ks,'--',color='#555',lw=1.5)
cx.errorbar(1+k.m,k.K_obs,yerr=[np.maximum(0,k.K_obs-k.ci_low),np.maximum(0,k.ci_high-k.K_obs)],fmt='o',color='#2768A2',ms=4,capsize=2.2)
cx.set_ylabel(r'$\widehat K$');cx.set_title('Cell-number sensitivity')
for a in [bx,cx]:
    a.set_xscale('log');a.set_xticks([1,2,4,8,16,32,64,128],['1','2','4','8','16','32','64','128']);a.set_xlabel('Relative noise variance')
for i,a in enumerate([ax,bx,cx]):
    a.spines[['top','right']].set_visible(False);a.text(-.16,1.05,chr(65+i),transform=a.transAxes,fontweight='bold',fontsize=13,va='bottom')
fig.tight_layout(pad=1.1,w_pad=1.4)
for ext in ['pdf','png','svg']:fig.savefig(OUT/f'Figure_S6_2_nats.{ext}',dpi=300,bbox_inches='tight')
