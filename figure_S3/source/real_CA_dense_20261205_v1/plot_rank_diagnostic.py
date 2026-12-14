from plot import *
e=pd.read_csv(R/'sensitivity_estimates.csv')
o=pd.read_csv(R/'overlap_summary.csv')
fig,axs=plt.subplots(1,3,figsize=(10.9,3.0))
for i,rank in enumerate([10,3]):
    u=e[(e.dataset=='PBMC140k')&(e['rank']==rank)&(e['mode']=='matched')&(e.split=='all')&(e.window=='primary')]
    plot_sensitivity(axs[i],u,f'PBMC: top {rank} PCs')
ax=axs[2]
for rank,c in [(10,'#2768A2'),(3,'#D07926')]:
    z=o[(o.dataset=='PBMC140k')&(o['rank']==rank)&(o.split=='all')].sort_values('retention')
    ax.errorbar(z.retention,z.overlap,yerr=[np.maximum(0,z.overlap-z.ci_low),np.maximum(0,z.ci_high-z.overlap)],color=c,marker='o',ms=3,capsize=2,label=f'{rank} PCs')
ax.set_xscale('log');ax.set_xticks(depth,[f'{100*f:g}%' for f in depth]);ax.set_xlabel('RNA retained');ax.set_ylabel('Reference subspace overlap');ax.set_ylim(.45,1.04);ax.set_title('Stability of recovered subspace');ax.legend(frameon=False,loc='lower right',fontsize=8);axes(ax)
fig.tight_layout();save(fig,'PBMC_rank_and_overlap_diagnostic')
