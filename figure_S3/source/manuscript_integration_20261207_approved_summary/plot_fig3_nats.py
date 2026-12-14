from pathlib import Path
import json,sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT=Path(__file__).resolve().parent
P=OUT.parent/'rmt_real_gaussian_prediction_20261206_v1/q1_to_q6_original_panels'
R=P.parent/'results';G=P.parent.parent/'real_gaussian_CA_20261205_v1'/'results'
sys.path.insert(0,str(P.parent));from predict import model,slope
cal=json.loads((R/'TRAIN_CALIBRATION.json').read_text())
tau=cal['tau'];ss=np.array(cal['signal_variances']);theta=np.array(cal['theta_Y']);p=cal['p']
q0=(np.load(G/'reference_spectrum.npz')['eigenvalues'][:6]-tau)/tau
d=pd.read_csv(R/'predicted_curves.csv').query("mode=='matched'")
k=pd.read_csv(R/'predicted_sensitivity.csv')
z=pd.read_csv(R/'predicted_ceiling.csv').query("mode=='matched'")
d['I_obs']*=np.log(2)
z[['I_obs_max_n','ci_low','ci_high']]*=np.log(2)
k[['K_obs','ci_low','ci_high']]*=np.log(2)
idx=[4,6,7,8,9,10];colors=['#e6550d','#2ca25f','#41b6c4','#2b8cbe','#807dba','#54278f']
ng=np.geomspace(d.n.min(),d.n.max(),500);xx=np.geomspace(1,1+k.m.max(),400)
q=ss[None,:]/(tau*xx[:,None]);ceiling=-.5*np.log(1-theta[None,:]*q/(1+q)).sum(1)
n=np.sort(d.loc[d.n>=8000,'n'].unique())
ks=[]
for x in xx:
 q=ss/(tau*x);v,_=model(n,q,q,theta,p);ks.append(slope(n,v))
curves=[]
for j,col in zip(idx,colors):
 w=d[d.noise_index==j].sort_values('n');q=ss/(tau+w.v.iloc[0])
 v,_=model(ng,q,q,theta,p);curves.append((w,col,v))
plt.rcParams.update({'font.size':7.0,'axes.titlesize':8.5,'axes.labelsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none',
                     'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,
                     'xtick.minor.size':1.5,'ytick.minor.size':1.5})
fig,axs=plt.subplots(6,3,figsize=(7.0,8.35))
tickset=np.array([.2,.5,1,2,5,10,20,50,100,200,500,1000,2000])
handles=[Line2D([0],[0],color=col,marker='o',ls='none',markersize=2.5) for col in colors]
for j,(ax,bx,cx) in enumerate(axs):
 qref=q0[j];xmin=qref/(1+k.m.max());label=rf'$q_{{{j+1}}}(v)$'
 for w,col,v in curves:
  ax.plot(ng,v,'--',lw=.88,color=col)
  ax.plot(w.n,w.I_obs,'o',ms=2.0,color=col,mew=0)
 ax.set(xscale='log',ylim=(-.2*np.log(2),6*np.log(2)),yticks=[0,2,4])
 ax.set_xticks([100,1000,10000,100000],labels=[r'$10^2$',r'$10^3$',r'$10^4$',r'$10^5$'])
 bx.plot(qref/xx,ceiling,'--',color='#555',lw=1)
 bx.errorbar(qref/(1+z.m),z.I_obs_max_n,yerr=[np.maximum(0,z.I_obs_max_n-z.ci_low),np.maximum(0,z.ci_high-z.I_obs_max_n)],fmt='o',ms=2.5,capsize=1.2,color='#2768A2',lw=.65)
 bx.set(ylim=(2.55*np.log(2),5.72*np.log(2)),yticks=[2,3])
 cx.plot(qref/xx,ks,'--',color='#555',lw=1)
 cx.errorbar(qref/(1+k.m),k.K_obs,yerr=[np.maximum(0,k.K_obs-k.ci_low),np.maximum(0,k.ci_high-k.K_obs)],fmt='o',ms=2.5,capsize=1.2,color='#2768A2',lw=.65)
 cx.set(ylim=(-55*np.log(2),1350*np.log(2)),yticks=[0,400,800])
 for a in [bx,cx]:
  a.set_xscale('log')
  # Keep an identical absolute-SNR coordinate range across all six rows.
  # Every row re-expresses the same aggregate curve; this makes the change
  # of reference coordinate visible rather than artificially rescaling it.
  lo,hi=q0.min()/(1+k.m.max())*.85,q0.max()*1.10
  show=np.array([.5,2,10,50,200,1000])
  a.set_xticks(show,[f'{t:g}' for t in show]);a.set_xlim(lo,hi)
 for a in [ax,bx,cx]:
  a.spines[['top','right']].set_visible(False)
  a.tick_params(axis='both',which='major',pad=1.4)
 ax.text(-.31,.5,rf'$k={j+1}$',transform=ax.transAxes,fontsize=9.0,fontweight='bold',ha='center',va='center')
 if j<5:ax.tick_params(labelbottom=False)
# Common column titles and x labels reduce repeated text.
for a,title in zip(axs[0],['A  Cell-number scaling','B  Information ceiling',r'C  Sensitivity, $\widehat K$']):
 a.set_title(title,fontsize=8.7,pad=5)
axs[-1,0].set_xlabel('Training cells',labelpad=2)
axs[-1,1].set_xlabel(r'SNR, $q_k(v)$',labelpad=2)
axs[-1,2].set_xlabel(r'SNR, $q_k(v)$',labelpad=2)
ratios=[int(1+k.loc[k.noise_index==i,'m'].iloc[0]) for i in idx]
fig.legend(handles,[rf'$1/{r}$' for r in ratios],title=r'Relative SNR, $q_k(v)/q_k(0)$',
           loc='upper center',bbox_to_anchor=(.55,.997),ncol=6,frameon=False,fontsize=7.6,
           title_fontsize=8.25,handlelength=1.0,columnspacing=1.4,handletextpad=.35,borderaxespad=.02)
fig.subplots_adjust(left=.107,right=.982,bottom=.065,top=.918,wspace=.40,hspace=.43)
for ext in ['pdf','png']:fig.savefig(OUT/f'Figure_S6_3_nats.{ext}',dpi=220)
print('Generated six rows; original aggregate data and model are unchanged.')
