#!/usr/bin/env python3
"""Render the accepted BBP figure from saved tables; no spectral or statistical refits."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, FixedLocator, FixedFormatter

ROOT = Path(__file__).resolve().parent.parent

def main(output_dir, png=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    def read(name):
        return pd.read_csv(ROOT/'data'/('11_'+name))
    calls=read('B_spike_calls_by_matrix.csv')
    cutoff=read('B_cutoff_curves_all_rules.csv')
    cutoff=cutoff.loc[cutoff.rule.astype(str).eq('99')].sort_values('U')
    rawmp=read('B_raw_MP_estimates.csv')
    counts=read('B_count_depth_summary.csv')
    fit=read('A_original_MP_fit_diagnostics.csv').set_index('matrix_id').loc['u0400_r1']
    call=calls.set_index('matrix_id').loc['u0400_r1']
    spec=read('A_displayed_spectrum.csv');e=spec.eigenvalue.to_numpy()
    mp=read('A_displayed_MP_density.csv');qq=read('A_displayed_bulk_QQ.csv')
    mass=fit.n_bulk/len(e)
    phasegrid=read('C_monotone_detection_curves.csv.gz').pivot(index='rank',columns='U',values='monotone_detection').sort_index()
    u=phasegrid.columns.to_numpy(float);prob=phasegrid.to_numpy()
    loge=np.log(u);xe=np.exp(np.r_[loge[0]-(loge[1]-loge[0])/2,(loge[:-1]+loge[1:])/2,loge[-1]+(loge[-1]-loge[-2])/2])
    rows=read('E_pathway_display_order.csv');ranks=np.arange(1,33)
    q=read('E_displayed_enrichment.csv').pivot(index='pathway_key',columns='rank',values='q_detection_matched_either_global').reindex(index=rows.pathway_key,columns=ranks).to_numpy()
    countfit=read('B_smooth_monotone_count_curve.csv');fu=countfit.U.to_numpy();smoothcount=countfit.smooth_monotone_count.to_numpy()
    noise=read('D_raw_information_and_noise_depth_summary.csv')
    info_curves=read('D_raw_information_and_noise_smooth_curves.csv')
    transition=read('D_transition_markers.csv').set_index('rank')
    hybrid_hist=read('A_hybrid_histogram.csv')
    tail_bins=np.r_[hybrid_hist.left.to_numpy(),hybrid_hist.right.iloc[-1]]
    BLUE='#287d9b';GRAY='#b4bfc6';GOLD='#ad853a';ORANGE='#c57834';INK='#34434e'
    COLORS={5:BLUE,10:'#657889',15:'#ad688c',20:GOLD,25:ORANGE,30:'#72824f'}
    SELECTED=list(COLORS)
    phasecmap=LinearSegmentedColormap.from_list('detection',['#f5f7f8',BLUE])
    qcmap=LinearSegmentedColormap.from_list('enrichment',['#fffdf9','#fde4be','#f5b474','#db784b','#a44531','#672820'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':7.3,'xtick.major.size':3,'ytick.major.size':3})

    def depth(ax,linear=False,compact=False):
        if linear:
            ax.set_xlim(25,915);ax.set_xticks([50,400,800] if compact else [50,200,400,600,800])
        else:
            ax.set_xscale('log');ax.set_xlim(43,925);ax.set_xticks([50,100,200,400,800]);ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.minorticks_off();ax.set_xlabel('Median HVG UMIs/cell')

    def draw_edge(ax):
        ax.scatter(rawmp.U,rawmp.raw_edge,color=GRAY,s=7,alpha=.65,lw=0,zorder=1)
        ax.plot(cutoff.U,cutoff.mp_edge,color=BLUE,lw=1.8,label='MP edge')
        depth(ax);ax.set_ylabel('MP upper edge')
        ax.set_ylim(float(rawmp.raw_edge.min())-.025,float(rawmp.raw_edge.max())+.025)

    def draw_count(ax):
        replicated=counts.n.gt(1); raw=calls.loc[calls.target_umi.lt(881)]
        ax.scatter(raw.U,raw.n_gap,s=7,color=GRAY,alpha=.6,lw=0)
        ax.errorbar(counts.loc[replicated,'U'],counts.loc[replicated,'raw_mean'],yerr=counts.loc[replicated,'raw_sd'],fmt='none',ecolor=GRAY,elinewidth=.8,capsize=1.4)
        ax.plot(fu,smoothcount,color=BLUE,lw=1.8,label='Smooth monotone trend')
        ax.scatter([881],[32],color=BLUE,s=20,marker='D',lw=0)
        depth(ax);ax.set_ylabel('Confident spike count');ax.set_ylim(0,36);ax.set_yticks([0,10,20,30])

    def spectrum_forward(x):
        x=np.asarray(x);return np.where(x<=3,x,3+np.log(np.maximum(x,1e-300)/3))
    def spectrum_inverse(t):
        t=np.asarray(t);return np.where(t<=3,t,3*np.exp(np.minimum(t-3,700)))
    assert np.allclose(spectrum_inverse(spectrum_forward(tail_bins)),tail_bins,rtol=1e-12)

    def draw_density(ax,log_y=False,legend=False):
        bins=tail_bins;h=hybrid_hist;total=h.total.to_numpy()/len(e)/np.diff(bins)
        signal=h['conservative spike'].to_numpy()/len(e)/np.diff(bins)
        ax.axvspan(float(fit.mp_lower),float(call.mp_edge),color=BLUE,alpha=.065,lw=0)
        ax.stairs(total,bins,fill=True,color=GRAY,lw=.3,alpha=.8,label='Eigenvalues')
        ax.stairs(signal,bins,fill=True,color=ORANGE,lw=.3,alpha=.95,label='Confident spikes')
        ax.plot(mp.eigenvalue,mp.density*mass,c=BLUE,lw=1.6,label='MP fit')
        ax.set_xscale('function',functions=(spectrum_forward,spectrum_inverse));ax.set_xlim(0,bins[-1])
        ax.set_xticks([0,1,2,3,10,30]);ax.minorticks_off()
        ax.axvline(3,color=INK,ls=':',lw=.65,alpha=.6)
        ax.set_xlabel('Eigenvalue (linear ≤ 3; log > 3)');ax.set_ylabel('Density')
        if log_y:
            ax.set_yscale('log');ax.set_ylim(total[total>0].min()*.4,total.max()*1.3)
        else:
            ax.set_ylim(0,total.max()*1.1)
            # Rug encodes eigenvalue positions, not bar heights, so even the isolated
            # high spikes are visible without changing the bulk density scale.
            ax.plot(spec.loc[spec.classification.eq('conservative spike'),'eigenvalue'],
                np.repeat(.035,int(call.n_gap)),linestyle='none',marker='|',markersize=7,
                color=ORANGE,markeredgewidth=1.25,transform=ax.get_xaxis_transform(),zorder=5)
        if legend:ax.legend(loc='upper right',frameon=False,fontsize=7.1,handlelength=1.4)

    def draw_qq(ax):
        limits=[min(qq.mp_quantile.min(),qq.empirical_quantile.min())*.88,max(qq.mp_quantile.max(),qq.empirical_quantile.max())*1.1]
        ax.plot(limits,limits,c=INK,lw=.7,ls='--')
        ax.scatter(qq.mp_quantile,qq.empirical_quantile,s=3,color=BLUE,lw=0,alpha=.6,rasterized=True)
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(limits);ax.set_ylim(limits)
        for a in [ax.xaxis,ax.yaxis]:a.set_major_locator(FixedLocator([.1,.5,2]));a.set_major_formatter(FixedFormatter(['0.1','0.5','2']))
        ax.minorticks_off();ax.set_xlabel('MP quantile');ax.set_ylabel('Empirical bulk quantile')

    def draw_phase(ax,cax,fig):
        mesh=ax.pcolormesh(xe,np.arange(.5,33.5),prob,cmap=phasecmap,vmin=0,vmax=1,shading='flat',rasterized=True)
        depth(ax);ax.set_ylim(32.5,.5);ax.set_yticks(ranks);ax.tick_params(axis='y',length=0,labelsize=7.2)
        ax.set_ylabel('PC rank at each UMI depth')
        cb=fig.colorbar(mesh,cax=cax,orientation='horizontal');cb.set_ticks([0,.5,1]);cb.set_label('Monotone detection frequency',fontsize=8)

    def draw_info(ax,rank,metric='increment',linear=True,compact=True):
        if metric=='increment':
            z=noise.loc[noise['rank'].eq(rank)].sort_values('U');a=z.n.gt(1)
            s=info_curves.loc[info_curves['rank'].eq(rank)].sort_values('U');color=COLORS[rank]
            uf=np.geomspace(z.loc[a,'U'].min(),z.loc[a,'U'].max(),600)
            lo=PchipInterpolator(np.log(z.loc[a,'U']),(z.raw_mean-z.raw_sd)[a])(np.log(uf))
            hi=PchipInterpolator(np.log(z.loc[a,'U']),(z.raw_mean+z.raw_sd)[a])(np.log(uf))
            ax.fill_between(uf,np.maximum(lo,1e-8),hi,color=color,alpha=.12,lw=0)
            ax.scatter(z.loc[a,'U'],z.loc[a,'raw_mean'],s=7,color=color,alpha=.55,lw=0)
            ax.scatter(z.loc[~a,'U'],z.loc[~a,'raw_mean'],s=21,color=color,marker='D',lw=0,zorder=4)
            ax.plot(s.U,s.information_raw_smooth,color=color,lw=1.65)
            ax.plot(s.U,s.null_mean_smooth,color='#65696c',ls='--',lw=1.2,zorder=5)
            onset=transition.loc[rank];px=float(onset.estimated_UMI);py=float(onset.fitted_information_at_marker)
            if onset.left_censored:
                ax.plot([px],[py],marker='<',ms=6,mfc='white',mec=INK,mew=1,linestyle='none',zorder=6)
            else:
                ax.axvline(px,color=INK,lw=.8,ls=':',alpha=.8)
                ax.plot([px],[py],marker='o',ms=5,mfc='white',mec=INK,mew=1,linestyle='none',zorder=6)
            depth(ax,linear=linear,compact=compact)
            ax.set_yscale('log');ax.set_ylim(3e-4,2);ax.set_yticks([.001,.01,.1,1],['0.001','0.01','0.1','1']);ax.minorticks_off()
            ax.set_ylabel(f'PC {rank} information (nats)',fontsize=8)
            return
    def draw_pathway(ax,cax,fig):
        score=-np.log10(np.clip(q,1e-300,1))
        mesh=ax.pcolormesh(np.arange(33),np.arange(21),score,cmap=qcmap,vmin=0,vmax=6,shading='flat',rasterized=True,edgecolors='none',linewidth=0,antialiased=False)
        ax.set_ylim(20,0);ax.set_xlim(0,32);ax.set_xticks(np.arange(32)+.5,ranks);ax.set_yticks(np.arange(20)+.5,rows.display_label,fontsize=8.5)
        ax.tick_params(axis='both',length=0);ax.set_xlabel('PC at 881 HVG UMIs/cell')
        for spine in ax.spines.values():spine.set_visible(False)
        cb=fig.colorbar(mesh,cax=cax,extend='max');cb.set_ticks([0,1.30103,2,4,6]);cb.set_ticklabels(['0','1.3','2','4','6']);cb.set_label('−log₁₀ adjusted enrichment P (q)',fontsize=8.5)

    def information_legend(fig,anchor,fontsize=7.5):
        handles=[Line2D([0],[0],color='#65696c',ls='--',lw=1.2,label='Permutation noise'),
            Line2D([0],[0],color=INK,ls=':',marker='o',mfc='white',ms=4,lw=.8,label='Fitted 50% detection'),
            Line2D([0],[0],color=INK,ls='none',marker='<',mfc='white',ms=5,label='Onset below sampled range')]
        fig.legend(handles=handles,loc='center',bbox_to_anchor=anchor,ncol=3,frameon=False,fontsize=fontsize,
            handlelength=1.8,columnspacing=1.1)

    def letter(fig,text,x,y):fig.text(x,y,text,fontsize=14,fontweight='bold',va='top',ha='left')

    # A/B swapped: one hybrid-scale spectrum plus QQ; MP edge plus count trend.
    fig=plt.figure(figsize=(14,13.8))
    draw_density(fig.add_axes([.065,.805,.275,.163]),legend=True)
    draw_qq(fig.add_axes([.405,.805,.13,.163]))
    draw_edge(fig.add_axes([.615,.805,.145,.163]))
    draw_count(fig.add_axes([.835,.805,.145,.163]))
    letter(fig,'A',.017,.99);letter(fig,'B',.565,.99)
    draw_phase(fig.add_axes([.065,.415,.265,.325]),fig.add_axes([.105,.355,.185,.012]),fig)
    letter(fig,'C',.017,.765);letter(fig,'D',.375,.765)
    for i,rank in enumerate(SELECTED):
        row,col=divmod(i,3)
        ax=fig.add_axes([.44+col*.205,.592-row*.187,.13,.145])
        draw_info(ax,rank)
        if row==0:ax.set_xlabel('')
    information_legend(fig,(.71,.355))
    draw_pathway(fig.add_axes([.29,.070,.64,.240]),fig.add_axes([.948,.08,.011,.20]),fig)
    letter(fig,'E',.017,.325)
    fig.savefig(output_dir/'BBP.pdf', dpi=300, facecolor='white')
    if png: fig.savefig(output_dir/'BBP.png', dpi=300, facecolor='white')
    plt.close(fig)

