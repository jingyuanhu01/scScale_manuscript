from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
CODE=Path(__file__).resolve().parent;R=CODE/'results';P=json.loads((CODE/'protocol.json').read_text())
sys.path.insert(0,str(CODE.parent));from report import select
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':10,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def axes(ax):
    ax.spines[['top','right']].set_visible(False)
def xformat(ax):
    ax.set_xscale('log');ax.set_xticks([1,2,4,8,16,32,64,128],['1','2','4','8','16','32','64','128'])
    ax.set_xlabel(r'Relative variance, $1+v/\tau$');axes(ax)
def panel(ax,v,title,y='K'):
    v=v.sort_values('noise_index')
    col='#2768A2'
    lo,hi=('ci_low','ci_high') if y=='K' else ('delta_ci_low','delta_ci_high')
    ax.errorbar(1+v.variance_multiplier,v[y],yerr=[np.maximum(0,v[y]-v[lo]),np.maximum(0,v[hi]-v[y])],color=col,lw=1.4,marker='o',ms=3.8,capsize=2.2,elinewidth=1.1)
    ax.axhline(0,ls=':',lw=.8,color='#aaaaaa')
    xformat(ax);ax.set_ylabel(r'Finite-range sensitivity, $\widehat{K}$' if y=='K' else r'Change in sensitivity, $\Delta\widehat{K}$');ax.set_title(title)
def main():
    e=pd.read_csv(R/'sensitivity_estimates.csv');o=pd.read_csv(R/'loading_overlap_summary.csv')
    primary=e[(e['rank']==P['primary_rank'])&(e.score=='I_heldout')&(e.n_min==8000)]
    fig,ax=plt.subplots(figsize=(4.35,2.9));panel(ax,primary,'Cell-number sensitivity (PBMC + Gaussian noise)');fig.tight_layout();save(fig,'Panel_D_gaussian_real')
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.85))
    panel(axs[0],primary,'Sensitivity (real PBMC)')
    panel(axs[1],primary,'Paired contrast to native RNA','delta_vs_native')
    fig.tight_layout();save(fig,'PBMC_gaussian_sensitivity_and_contrast')
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.85))
    for rank,c in [(3,'#2768A2'),(10,'#D07926')]:
        for ax,n in zip(axs,[8000,128000]):
            v=o[(o['rank']==rank)&(o.n==n)].sort_values('noise_index')
            ax.errorbar(1+v.variance_multiplier,v.overlap,yerr=[np.maximum(0,v.overlap-v.ci_low),np.maximum(0,v.ci_high-v.overlap)],color=c,marker='o',ms=3.5,lw=1.3,capsize=2,label=f'{rank} PCs')
            ax.set_title(f'{n:,} training cells');ax.set_ylabel('Reference loading overlap');ax.set_ylim(0,1.04);xformat(ax)
    axs[0].legend(frameon=False,fontsize=8,loc='lower left');fig.tight_layout();save(fig,'Gaussian_loading_overlap')
    # All score estimators and predeclared windows, rank-three sensitivity.
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.85))
    for ax,score in zip(axs,['I_heldout','I_noise_averaged']):
        for win,c,marker in zip([4000,8000,16000],['#42945D','#2768A2','#D07926'],['s','o','^']):
            v=e[(e['rank']==P['primary_rank'])&(e.score==score)&(e.n_min==win)].sort_values('noise_index')
            ax.errorbar(1+v.variance_multiplier,v.K,yerr=[np.maximum(0,v.K-v.ci_low),np.maximum(0,v.ci_high-v.K)],color=c,marker=marker,ms=3.2,lw=1.1,capsize=1.8,label=f'n ≥ {win:,}')
        ax.axhline(0,ls=':',lw=.8,color='#aaaaaa');xformat(ax);ax.set_ylabel(r'Finite-range sensitivity, $\widehat{K}$');ax.set_title('Independent noisy test' if score=='I_heldout' else 'Noise-averaged test covariance')
    axs[0].legend(frameon=False,fontsize=8);fig.tight_layout();save(fig,'Gaussian_window_sensitivity')
    # Matched-noise scaling curve and subspace-alignment diagnostic.
    c=pd.read_csv(R/'learning_curves.csv');c=c[c['rank']==P['primary_rank']]
    fig,ax=plt.subplots(figsize=(4.5,3.5));colors=plt.cm.viridis(np.linspace(.1,.9,len(P['variance_multipliers'])))
    for j,color in enumerate(colors):
        z=c[c.noise_index==j].sort_values('n')
        ax.plot(z.n,z.I_heldout,'o-',ms=2,lw=1.25,color=color,label=f'{1+P["variance_multipliers"][j]:g}')
    ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylabel('Information score (nats)');ax.set_title('PBMC with controlled Gaussian noise');axes(ax);ax.legend(title=r'$1+v/\tau$',fontsize=7,ncol=2,frameon=False);fig.tight_layout();save(fig,'Gaussian_learning_curves')
    # Four-panel candidate, unchanged original A-C, clearly distinguish additive Gaussian D.
    old=pd.read_csv(CODE.parent/'results'/'crossed_summary.csv');tail=pd.read_csv(CODE.parent/'results'/'paired_tail_bootstrap.csv');g=old[old.dataset=='PBMC140k'];t=tail[tail.dataset=='PBMC140k']
    ds=[.02,.05,.1,.2,.5,1.];palette=['#54278f','#807dba','#2b8cbe','#41b6c4','#2ca25f','#e6550d'];modes=['matched','train_only','test_only'];mcols=['#2768A2','#D07926','#42945D'];mlabs=['Training and test noise','Training noise only','Test noise only']
    fig,axs=plt.subplots(2,2,figsize=(8.9,6.0))
    for j,mode in enumerate(modes[:2]):
        ax=axs[0,j]
        for f,col in zip(ds,palette):
            v=select(g,mode,f).sort_values('n');x=v.n.to_numpy();y=v.I_mean.to_numpy();sd=v.I_sd.to_numpy()
            ax.plot(x,y,'o-',color=col,ms=3,lw=1.5);ax.fill_between(x,y-sd,y+sd,color=col,alpha=.09,lw=0)
        ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylim(1.8,6.25);ax.set_title(['Training and test depth varied together','Training depth varied; test depth fixed'][j]);ax.set_ylabel('Information score (nats)')
    ax=axs[1,0]
    for mode,col,lab in zip(modes,mcols,mlabs):
        v=t[t['mode']==mode].sort_values('depth');y=v.I_high.to_numpy();lo=y-v.I_high_ci_low.to_numpy();hi=v.I_high_ci_high.to_numpy()-y
        ax.errorbar(v.depth,y,yerr=[lo,hi],marker='o',ms=4,lw=1.4,capsize=2,color=col,label=lab)
    ax.set_xscale('log');ax.set_xticks(ds,[f'{100*f:g}%' for f in ds]);ax.set_xlabel('RNA retained');ax.set_ylabel('Information score (nats)');ax.set_title('Observed near-plateau information (128k cells)');ax.legend(frameon=False,fontsize=8,loc='lower right')
    panel(axs[1,1],primary,'Cell-number sensitivity (added Gaussian noise)')
    for i,ax in enumerate(axs.flat):axes(ax);ax.text(-.15,1.06,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom')
    fig.legend([Line2D([0],[0],color=c,marker='o',lw=1.5) for c in palette],[f'{100*f:g}%' for f in ds],title='RNA retained',loc='upper center',bbox_to_anchor=(.5,1.013),ncol=6,frameon=False)
    fig.tight_layout(rect=[0,0,1,.91],pad=1.2,h_pad=1.6);save(fig,'Gokul_summary_gaussian_D')
if __name__=='__main__':main()
