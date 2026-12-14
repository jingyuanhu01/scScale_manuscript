from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
D=Path(__file__).resolve().parent;R=D/'results';ROOT=D.parent.parent
P=json.loads((D/'protocol.json').read_text());S=json.loads((D/'STABLE_RANGES.json').read_text())
Q=pd.read_csv(R/'CONFIRMATION_STABLE_SUMMARY.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.8})
names={'COMBAT':'COMBAT','DOGMA':'DOGMA-seq'}
methods={'log_normalized':'Log normalization','sqrt_normalized':'Square-root normalization'}
colors=['#54278f','#807dba','#2b8cbe','#41b6c4','#2ca25f','#e6550d']
def fig_for(name,method,all_depths=False):
    F=pd.read_csv(R/f'{name}_per_depth_fits.csv');C=pd.read_csv(R/f'{name}_learning_curves.csv')
    lo=S[name][method]['min_retention'];q=Q[(Q.dataset==name)&(Q.method==method)].iloc[0]
    f=F[F.method==method].sort_values('retention');c=C[C.method==method]
    if not all_depths:
        f=f[f.retention>=lo];c=c[c.retention>=lo]
    d=f.retention.to_numpy()
    fig,ax=plt.subplots(1,3,figsize=(10.7,3.62),gridspec_kw={'width_ratios':[1.35,1,1]})
    show=d[np.unique(np.round(np.linspace(0,len(d)-1,min(6,len(d)))).astype(int))];handles=[]
    for ret,col in zip(show,colors):
        u=f[np.isclose(f.retention,ret)].iloc[0];z=c[np.isclose(c.retention,ret)].sort_values('n')
        n=np.geomspace(z.n.min(),z.n.max(),400)
        ax[0].plot(n,u.I_inf-u.C*np.log1p(u.A/n),'--',color=col,lw=1.2)
        ax[0].plot(z.n,z.I_obs,'o',color=col,ms=2.9,mew=0)
        lab=f'{u.median_UMI/1000:.2f}k' if u.median_UMI>=1000 else f'{u.median_UMI:.0f}'
        handles.append(Line2D([0],[0],color=col,marker='o',lw=1.2,linestyle='--',markersize=3,label=lab))
    ax[0].set_xscale('log');ax[0].set(xlabel='Training cells',ylabel='Information score',title='Cell-number scaling')
    ax[0].legend(handles=handles,title='UMIs/cell',loc='lower right',ncol=2,fontsize=7.3,title_fontsize=8,frameon=True,framealpha=.94,edgecolor='white',columnspacing=.75,handlelength=1.3,handletextpad=.4,labelspacing=.32)
    for a,field,title,ylab in zip(ax[1:],['I_inf','K'],['Information ceiling','Cell-number sensitivity'],[r'$I_\infty^n$',r'$K=C_1A_1$']):
        y=f[field].to_numpy();l=f[field+'_lo'].to_numpy();h=f[field+'_hi'].to_numpy()
        a.plot(f.median_UMI,y,color='#2768A2',lw=1.2)
        a.errorbar(f.median_UMI,y,yerr=[np.maximum(0,y-l),np.maximum(0,h-y)],fmt='o',color='#2768A2',ms=3.8,capsize=2,lw=1)
        if all_depths:
            a.axvspan(f[f.retention>=lo].median_UMI.min(),f.median_UMI.max(),color='#ccdfed',alpha=.25,zorder=-2)
        if field=='K' and f.boundary.any():
            b=f[f.boundary];a.scatter(b.median_UMI,b.K,marker='s',facecolors='white',edgecolors='#bb5300',s=25,zorder=4,label='Fit boundary')
            a.legend(fontsize=7,frameon=False)
        a.set(xlabel='UMIs per cell',ylabel=ylab,title=title)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k' if x>=1000 else f'{x:.0f}'))
    for i,a in enumerate(ax):
        a.spines[['top','right']].set_visible(False)
        a.text(-.16,1.06,chr(65+i),transform=a.transAxes,fontweight='bold',fontsize=12,va='bottom')
    fig.suptitle(f"{names[name]}  |  {methods[method]}  |  80 independent repetitions"+(' (all depths)' if all_depths else ''),fontsize=11,y=.985)
    caption='Points: measured information; dashed lines: RMT fits. Error bars: 95% bootstrap intervals.'
    if all_depths:caption+=' Shading: preselected loading-stable range.'
    else:caption+=f' RNA-only stable retention: {lo:.0%}–100%.'
    fig.text(.5,.012,caption,ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.045,1,.91),w_pad=1.9)
    return fig
order=[('DOGMA','sqrt_normalized'),('COMBAT','log_normalized'),('COMBAT','sqrt_normalized'),('DOGMA','log_normalized')]
with PdfPages(ROOT/'UMI_practical_confirmation_all.pdf') as pdf:
    fig,ax=plt.subplots(figsize=(11.5,5.0));ax.axis('off')
    fig.suptitle('Independent validation of UMI-depth effects',fontsize=15,fontweight='bold',y=.96)
    header=['Dataset','Preprocessing','UMI retention','Mean $R^2$','Ceiling: full → low','K: full → low','ΔK (95% CI)']
    rows=[]
    for name,m in order:
        x=Q[(Q.dataset==name)&(Q.method==m)].iloc[0]
        rows.append([names[name],methods[m],f'{x.min_retention:.0%}–100%',f'{x.mean_R2:.3f}',f'{x.I_native:.3f} → {x.I_low:.3f}',f'{x.K_native:.2f} → {x.K_low:.2f}',f'{x.delta_K:.2f} [{x.delta_K_lo:.2f}, {x.delta_K_hi:.2f}]'])
    t=ax.table(cellText=rows,colLabels=header,cellLoc='center',colLoc='center',colWidths=[.12,.19,.12,.10,.15,.14,.21],bbox=[-.015,.32,1.03,.50])
    t.auto_set_font_size(False);t.set_fontsize(9)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor('#d9d9d9');cell.set_linewidth(.5)
        if i==0:cell.set_facecolor('#dceaf3');cell.set_text_props(weight='bold')
        elif i%2:cell.set_facecolor('#f5f7f8')
    ax.text(0,.22,'Preselected stable ranges were determined from fresh RNA-only loading checks before validation scores.\n'
        '80 fresh paired thinning and cell-sampling repetitions at each dataset/method. All tested combinations are reported.\n'
        'ΔK compares lower UMI with native UMI. A positive value indicates greater cell-number sensitivity.\n'
        'These are repeated measurements on the same underlying datasets, not independent biological cohorts.',va='top',fontsize=9.5)
    pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
    for name,method in order:
        fig=fig_for(name,method)
        label='sqrt' if method=='sqrt_normalized' else 'log'
        for ext in ['pdf','png','svg']:
            fig.savefig(R/f'UMI_confirmation_{name}_{label}.{ext}',bbox_inches='tight',dpi=300)
        fig.savefig(ROOT/f'UMI_confirmation_{name}_{label}.pdf',bbox_inches='tight')
        pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
with PdfPages(ROOT/'UMI_practical_confirmation_all_depths.pdf') as pdf:
    for name,method in order:
        fig=fig_for(name,method,True);pdf.savefig(fig,bbox_inches='tight');plt.close(fig)
print('Wrote candidate and full confirmation PDFs.')
