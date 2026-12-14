from common_dense import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from report import select
R=CODE/'results'
labels={'PBMC140k':'PBMC','DOGMA':'DOGMA-seq','COMBAT':'COMBAT','FlexV2':'Flex v2'}
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':10,'pdf.fonttype':42,'svg.fonttype':'none'})
colors=['#54278f','#807dba','#2b8cbe','#41b6c4','#2ca25f','#e6550d'];depth=[.02,.05,.1,.2,.5,1.]
def save(fig,name):
    for ext in ['pdf','png','svg']:fig.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
def axes(ax):
    ax.spines[['top','right']].set_visible(False)
def plot_sensitivity(ax,v,title,label=''):
    v=v.sort_values('retention')
    ax.errorbar(v.retention,v.K,yerr=[v.K-v.ci_low,v.ci_high-v.K],color='#2768A2',marker='o',lw=1.4,ms=3.7,capsize=2,elinewidth=1,label=label or None)
    ax.axhline(0,ls=':',lw=.8,color='#999999')
    ax.set_xscale('log');ax.set_xticks(depth,[f'{100*f:g}%' for f in depth]);ax.set_xlabel('RNA retained');ax.set_ylabel(r'Finite-range sensitivity, $\widehat{K}$');ax.set_title(title);axes(ax)
def main():
    est=pd.read_csv(R/'sensitivity_estimates.csv');rk=pd.read_csv(R/'dataset_fit_ranking.csv')
    primary=est[(est['rank']==10)&(est['mode']=='matched')&(est.window=='primary')]
    selected=str(rk.dataset.iloc[0])
    validation=primary[primary.split=='validation'];whole=primary[primary.split=='all']
    f,a=plt.subplots(figsize=(4.3,2.9));plot_sensitivity(a,whole[whole.dataset==selected],f'Cell-number sensitivity ({labels[selected]})')
    f.tight_layout();save(f,'Panel_D_real_selected')
    # Report every dataset with the same primary protocol; discovery vs validation separately available in CSV.
    fig,axs=plt.subplots(2,2,figsize=(8.9,6.0),sharey=False)
    for i,(ax,ds) in enumerate(zip(axs.flat,rk.dataset)):
        rr=rk[rk.dataset==ds].iloc[0]
        plot_sensitivity(ax,whole[whole.dataset==ds],f'{labels[ds]} (validation predictive R² = {rr.validation_R2:.2f})')
        ax.text(-.15,1.03,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=12)
    fig.tight_layout(pad=1.2);save(fig,'All_real_sensitivity')
    # Validation-only fit ranking and sensitivity across all datasets.
    fig,axs=plt.subplots(2,2,figsize=(8.9,6.0))
    for i,(ax,ds) in enumerate(zip(axs.flat,rk.dataset)):
        plot_sensitivity(ax,validation[validation.dataset==ds],f'{labels[ds]} (held-out repeats)')
        ax.text(-.15,1.03,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=12)
    fig.tight_layout(pad=1.2);save(fig,'All_real_sensitivity_validation')
    # Show aligned subspace stability diagnostic for all retentions and both ranks.
    o=pd.read_csv(R/'overlap_summary.csv');fig,axs=plt.subplots(2,2,figsize=(8.9,5.5),sharey=True)
    for ax,ds in zip(axs.flat,rk.dataset):
        for rank,c in [(10,'#2768A2'),(3,'#D07926')]:
            v=o[(o.dataset==ds)&(o['rank']==rank)&(o.split=='all')].sort_values('retention')
            ax.errorbar(v.retention,v.overlap,yerr=[np.maximum(0,v.overlap-v.ci_low),np.maximum(0,v.ci_high-v.overlap)],marker='o',ms=3,lw=1.2,capsize=2,color=c,label=f'{rank} PCs')
        ax.set_title(labels[ds]);ax.set_ylim(0,1.05);ax.set_xlabel('RNA retained');ax.set_ylabel('Reference subspace overlap');ax.set_xscale('log');ax.set_xticks(depth,[f'{100*f:g}%' for f in depth]);axes(ax)
    axs[0,0].legend(frameon=False,fontsize=8,loc='lower right');fig.tight_layout();save(fig,'All_real_subspace_overlap')
    # D candidate with prior approved PBMC A-C unchanged.
    old=pd.read_csv(CODE.parent/'results'/'crossed_summary.csv');tail=pd.read_csv(CODE.parent/'results'/'paired_tail_bootstrap.csv')
    g=old[old.dataset=='PBMC140k'];t=tail[tail.dataset=='PBMC140k']
    modes=['matched','train_only','test_only'];mcols=['#2768A2','#D07926','#42945D'];mlabs=['Training and test noise','Training noise only','Test noise only']
    fig,axs=plt.subplots(2,2,figsize=(8.9,6.0))
    for j,mode in enumerate(modes[:2]):
        ax=axs[0,j]
        for f,c in zip(depth,colors):
            v=select(g,mode,f).sort_values('n');x=v.n.to_numpy();y=v.I_mean.to_numpy();sd=v.I_sd.to_numpy()
            ax.plot(x,y,'o-',color=c,ms=3,lw=1.5);ax.fill_between(x,y-sd,y+sd,color=c,alpha=.09,lw=0)
        ax.set_xscale('log');ax.set_xlabel('Training cells');ax.set_ylim(1.8,6.25);ax.set_title(['Training and test depth varied together','Training depth varied; test depth fixed'][j]);ax.set_ylabel('Information score (nats)')
    ax=axs[1,0]
    for mode,c,l in zip(modes,mcols,mlabs):
        v=t[t['mode']==mode].sort_values('depth');y=v.I_high.to_numpy();lo=y-v.I_high_ci_low.to_numpy();hi=v.I_high_ci_high.to_numpy()-y
        ax.errorbar(v.depth,y,yerr=[lo,hi],marker='o',ms=4,lw=1.4,capsize=2,color=c,label=l)
    ax.set_xscale('log');ax.set_xticks(depth,[f'{100*f:g}%' for f in depth]);ax.set_xlabel('RNA retained');ax.set_ylabel('Information score (nats)');ax.set_title('Observed near-plateau information (128k cells)');ax.legend(frameon=False,fontsize=8,loc='lower right')
    plot_sensitivity(axs[1,1],whole[whole.dataset==selected],f'Cell-number sensitivity ({labels[selected]})')
    for i,ax in enumerate(axs.flat):axes(ax);ax.text(-.15,1.06,chr(65+i),transform=ax.transAxes,fontweight='bold',fontsize=12,va='bottom')
    fig.legend([Line2D([0],[0],color=c,marker='o',lw=1.5) for c in colors],[f'{100*f:g}%' for f in depth],title='RNA retained',loc='upper center',bbox_to_anchor=(.5,1.013),ncol=6,frameon=False)
    fig.tight_layout(rect=[0,0,1,.91],pad=1.2,h_pad=1.6);save(fig,'Gokul_summary_real_D')
if __name__=='__main__':main()
