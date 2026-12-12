#!/usr/bin/env python3
"""Assemble accepted T-cell analyses into one supplementary figure, on the lab."""
from pathlib import Path
import hashlib, json, shutil, datetime
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator, make_smoothing_spline
from scipy.optimize import minimize
from scipy.special import comb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter, FixedLocator, FixedFormatter, MaxNLocator

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_supplementary_figure_20261105/revision2'
F=W/'figures'; T=W/'source_data'; P=F/'panels'; X=F/'additional'
for folder in [F,T,P,X,W/'provenance']: folder.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'jingyuan'
GAP=BASE/'tcell_gap_cutoff_20261105'
EM=BASE/'tcell_gap_emergence_20261105'
MP=BASE/'tcell_conservative_mp_edge_20261105'
FIT=MP/'clean_400'
BIO=BASE/'tcell_all32_heatmaps_20261105'
INFO=BASE/'tcell_smooth_information_selected_20261105'
sources=[]

def read(path,dest=None):
    sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),package_path=dest))
    if dest: shutil.copy2(path,T/dest)
    return pd.read_csv(path)

calls=read(GAP/'tables/spike_counts.csv','B_spike_calls_by_matrix.csv')
cutoff=read(GAP/'tables/cutoff_curves.csv','B_cutoff_curves_all_rules.csv')
cutoff=cutoff.loc[cutoff.rule.astype(str).eq('99')].sort_values('U')
rawgap=read(GAP/'tables/raw_gap_cutoffs.csv','B_raw_gap_cutoffs.csv')
rawmp=read(MP/'tables/matrix_edges.csv','B_raw_MP_estimates.csv')
counts=read(EM/'tables/count_depth_summary.csv','B_count_depth_summary.csv')
countcurve=read(EM/'tables/monotone_count_curve.csv','B_monotone_count_curve.csv')
fits=read(FIT/'tables/fit_diagnostics.csv','A_original_MP_fit_diagnostics.csv')
specs=read(FIT/'tables/spectra_400.csv.gz')
densities=read(FIT/'tables/mp_density.csv.gz')
quantiles=read(FIT/'tables/qq.csv.gz')
ident='u0400_r1'
fit=fits.set_index('matrix_id').loc[ident]
call=calls.set_index('matrix_id').loc[ident]
spec=specs.loc[specs.matrix_id.eq(ident)].copy()
e=spec.eigenvalue.to_numpy()
spec['classification']=np.where(e>call.gap_cutoff,'conservative spike',np.where(e>call.mp_edge,'uncertain','MP bulk'))
spec.to_csv(T/'A_displayed_spectrum.csv',index=False)
mp=densities.loc[densities.matrix_id.eq(ident)].copy()
qq=quantiles.loc[quantiles.matrix_id.eq(ident)].copy()
mp.to_csv(T/'A_displayed_MP_density.csv',index=False)
qq.to_csv(T/'A_displayed_bulk_QQ.csv',index=False)
mass=fit.n_bulk/len(e)
phase=read(EM/'tables/monotone_detection_curves.csv.gz','C_monotone_detection_curves.csv.gz')
phase_obs=read(EM/'tables/rank_phase_summary.csv','C_detection_depth_summary.csv')
phasegrid=phase.pivot(index='rank',columns='U',values='monotone_detection').sort_index()
u=phasegrid.columns.to_numpy(float);prob=phasegrid.to_numpy()
loge=np.log(u);xe=np.exp(np.r_[loge[0]-(loge[1]-loge[0])/2,(loge[:-1]+loge[1:])/2,loge[-1]+(loge[-1]-loge[-2])/2])
information=read(INFO/'tables/depth_summary_selected.csv','D_information_depth_summary.csv')
smooth=read(INFO/'tables/smoothed_information_selected.csv','D_information_smooth_curves.csv')
read(INFO/'tables/smoothing_selection.csv','D_smoothing_selection_all32.csv')
rawinfo=read(BASE/'tcell_pc16_32_information_20261105/tables/ordered_pc_information.csv.gz','D_information_by_matrix_all32.csv.gz')
crossings=read(EM/'tables/rank_crossings.csv','D_spectral_transition_estimates_all32.csv').set_index('rank')
enrichment=read(BIO/'tables/pathway_enrichment_merged_all625.csv.gz','E_enrichment_all625_by_PC.csv.gz')
rows=read(BIO/'tables/heatmap_overview_pathway_selection.csv','E_pathway_display_order.csv')
ordering=[]
for key in rows.pathway_key:
    z=enrichment.loc[enrichment.pathway_key.eq(key)].sort_values('rank')
    hits=z.loc[z.supported_either]
    first=int(hits.iloc[0]['rank']) if len(hits) else 99
    firstq=float(hits.iloc[0].q_detection_matched_either_global) if len(hits) else 1.
    ordering.append(dict(pathway_key=key,first_supported_PC=first,early_PC1_5=first<=5,q_at_first_supported_PC=firstq))
rows=rows.merge(pd.DataFrame(ordering),on='pathway_key',validate='one_to_one').sort_values(['first_supported_PC','q_at_first_supported_PC','pathway_key']).reset_index(drop=True)
rows.to_csv(T/'E_pathway_display_order.csv',index=False)
keys=rows.pathway_key.to_list();ranks=np.arange(1,33)
q=enrichment.pivot(index='pathway_key',columns='rank',values='q_detection_matched_either_global').reindex(index=keys,columns=ranks).to_numpy()
supported=enrichment.pivot(index='pathway_key',columns='rank',values='supported_either').reindex(index=keys,columns=ranks).to_numpy(bool)
display=enrichment.loc[enrichment.pathway_key.isin(keys)].merge(rows[['pathway_key','display_label']],on='pathway_key',validate='many_to_one')
display.to_csv(T/'E_displayed_enrichment.csv',index=False)
shutil.copy2(BIO/'figures/all_supported_pathways_by_pc1_32.pdf',X/'E_all138_supported_pathways.pdf')

BLUE='#287d9b';GRAY='#b4bfc6';GOLD='#ad853a';ORANGE='#c57834';INK='#34434e'
COLORS={5:BLUE,10:'#657889',15:'#ad688c',20:GOLD,25:ORANGE,30:'#72824f'}
SELECTED=list(COLORS)
phasecmap=LinearSegmentedColormap.from_list('detection',['#f5f7f8',BLUE])
qcmap=LinearSegmentedColormap.from_list('enrichment',['#fffdf9','#fde4be','#f5b474','#db784b','#a44531','#672820'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':7.3,'xtick.major.size':3,'ytick.major.size':3})

# A degree-five Bernstein trend has nonnegative derivative when its ordered
# control coefficients increase. Preserve the accepted endpoints; leave C exact.
cx=np.log(counts.U.to_numpy());cx=(cx-cx[0])/(cx[-1]-cx[0])
def bernstein(x):return np.column_stack([comb(5,j)*x**j*(1-x)**(5-j) for j in range(6)])
design=bernstein(cx);start=float(counts.iloc[0].monotone_mean);delta=32-start
target=counts.monotone_mean.to_numpy();weights=counts.n.to_numpy(float)
def coefficients(increments):return np.r_[start,start+np.cumsum(increments)]
def objective(increments):return np.sum(weights*(design@coefficients(increments)-target)**2)
result=minimize(objective,np.repeat(delta/5,5),method='SLSQP',bounds=[(0,delta)]*5,
    constraints=[{'type':'eq','fun':lambda d:d.sum()-delta}],options={'ftol':1e-11,'maxiter':1000})
assert result.success,result.message
coefs=coefficients(result.x)
fu=countcurve.U.to_numpy();fx=(np.log(fu)-np.log(fu[0]))/(np.log(fu[-1])-np.log(fu[0]))
smoothcount=bernstein(fx)@coefs
assert np.all(np.diff(coefs)>=-1e-9) and np.all(np.diff(smoothcount)>=-1e-9)
assert np.allclose(smoothcount[[0,-1]],[start,32],atol=1e-8)
pd.DataFrame(dict(U=fu,smooth_monotone_count=smoothcount,accepted_C_probability_sum=countcurve.monotone_mean,
    difference_from_C=smoothcount-countcurve.monotone_mean)).to_csv(T/'B_smooth_monotone_count_curve.csv',index=False)
pd.DataFrame(dict(index=np.arange(6),coefficient=coefs)).to_csv(T/'B_monotone_Bernstein_coefficients.csv',index=False)

# Show raw information beside the actual permutation baseline. Adding the
# baseline back to the accepted excess fit preserves the signal fit exactly.
noise=rawinfo.groupby(['rank','target_umi']).agg(U=('U','mean'),n=('matrix_id','size'),
    raw_mean=('information_raw','mean'),raw_sd=('information_raw','std'),
    null_mean=('information_null','mean'),null_mean_sd=('information_null','std')).reset_index()
noise=noise.loc[noise['rank'].isin(SELECTED)].copy()
noise.to_csv(T/'D_raw_information_and_noise_depth_summary.csv',index=False)
info_curves=[];transition_rows=[]
for rank in SELECTED:
    z=noise.loc[noise['rank'].eq(rank)].sort_values('U');s=smooth.loc[smooth['rank'].eq(rank)].sort_values('U')
    lx=np.log(z.U.to_numpy());scale=lx[-1]-lx[0];xx=(lx-lx[0])/scale
    nullfit=make_smoothing_spline(xx,z.null_mean.to_numpy(),w=z.n.to_numpy(float),lam=.1)
    nul=nullfit((np.log(s.U.to_numpy())-lx[0])/scale);assert (nul>0).all()
    frame=pd.DataFrame(dict(rank=rank,U=s.U.to_numpy(),null_mean_smooth=nul,
        information_excess_smooth=s.increment.to_numpy(),information_raw_smooth=s.increment.to_numpy()+nul))
    info_curves.append(frame)
    cr=crossings.loc[rank];uc=float(cr.fitted_umi_50)
    value=float(PchipInterpolator(np.log(frame.U),frame.information_raw_smooth)(np.log(uc)))
    transition_rows.append(dict(rank=rank,estimated_UMI=uc,left_censored=bool(cr.left_censored_50),
        fitted_information_at_marker=value,definition='50% of accepted monotone spectral detection frequency in panel C'))
info_curves=pd.concat(info_curves,ignore_index=True);info_curves.to_csv(T/'D_raw_information_and_noise_smooth_curves.csv',index=False)
transition=pd.DataFrame(transition_rows).set_index('rank');transition.to_csv(T/'D_transition_markers.csv')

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

def histogram_table(bins,name):
    out=pd.DataFrame({'left':bins[:-1],'right':bins[1:]})
    for c in ['MP bulk','uncertain','conservative spike']:
        out[c]=np.histogram(spec.loc[spec.classification.eq(c),'eigenvalue'],bins)[0]
    out['total']=out[['MP bulk','uncertain','conservative spike']].sum(axis=1)
    assert out.total.sum()==len(e)
    assert out['conservative spike'].sum()==int(call.n_gap)
    assert np.isclose(np.sum(out.total.to_numpy()/len(e)/np.diff(bins)*np.diff(bins)),1)
    out.to_csv(T/f'A_{name}_histogram.csv',index=False)
    return out

tail_bins=np.unique(np.r_[np.arange(0,3,.045),np.geomspace(3,e.max()*1.1,32),call.mp_edge,call.gap_cutoff])
hybrid_hist=histogram_table(tail_bins,'hybrid')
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
    z=information.loc[information['rank'].eq(rank)].sort_values('U');a=z.n.gt(1)
    s=smooth.loc[smooth['rank'].eq(rank)].sort_values('U');color=COLORS[rank]
    uf=np.geomspace(z.loc[a,'U'].min(),z.loc[a,'U'].max(),600)
    lo=PchipInterpolator(np.log(z.loc[a,'U']),(z[metric]-z[metric+'_sd'])[a])(np.log(uf))
    hi=PchipInterpolator(np.log(z.loc[a,'U']),(z[metric]+z[metric+'_sd'])[a])(np.log(uf))
    ax.fill_between(uf,lo,hi,color=color,alpha=.12,lw=0)
    ax.scatter(z.loc[a,'U'],z.loc[a,metric],s=7,color=color,alpha=.55,lw=0)
    ax.scatter(z.loc[~a,'U'],z.loc[~a,metric],s=21,color=color,marker='D',lw=0,zorder=4)
    ax.plot(s.U,s[metric],color=color,lw=1.65,label=f'PCs 1–{rank}' if metric=='cumulative' else f'PC {rank}')
    depth(ax,linear=linear,compact=compact)
    if metric=='increment':
        low=min(0,(z[metric]-z[metric+'_sd'].fillna(0)).min(),s[metric].min())
        high=max((z[metric]+z[metric+'_sd'].fillna(0)).max(),s[metric].max())
        ax.set_ylim(low-.02*(high-low),high+.07*(high-low));ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.axhline(0,color=INK,lw=.5,alpha=.35)
        ax.set_ylabel(f'PC {rank} information\nabove null (nats)',fontsize=8)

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

checks=[]
def save(fig,path,check_labels=False):
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    if check_labels:
        for ax in fig.axes:
            labs=[t for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
            boxes=[t.get_window_extent(renderer) for t in labs]
            for i,b in enumerate(boxes):
                for j,c in enumerate(boxes[:i]):assert not b.overlaps(c),f'overlapping y ticks: {labs[i].get_text()} / {labs[j].get_text()}'
    for ext in ['pdf','svg','png']:fig.savefig(path.with_suffix('.'+ext),dpi=300,facecolor='white')
    checks.append(dict(figure=str(path.relative_to(W)),axes=len(fig.axes),pathway_or_rank_tick_overlap_checked=check_labels))
    plt.close(fig)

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
save(fig,F/'supplementary_figure_A_E',check_labels=True)

# Individual editable panels, and the additional diagnostics retained together.
fig,axes=plt.subplots(1,2,figsize=(7.5,3.4));draw_edge(axes[0]);draw_count(axes[1]);fig.subplots_adjust(left=.10,right=.98,bottom=.19,top=.97,wspace=.35);save(fig,P/'B_MP_edge_and_spike_count')
fig,axes=plt.subplots(1,2,figsize=(8.8,3.4),gridspec_kw={'width_ratios':[1.6,1]});draw_density(axes[0],legend=True);draw_qq(axes[1]);fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.97,wspace=.30);save(fig,P/'A_MP_spectrum_and_QQ_400')
fig,ax=plt.subplots(figsize=(6.6,3.8));draw_density(ax,log_y=True,legend=True);fig.subplots_adjust(left=.12,right=.98,bottom=.18,top=.97);save(fig,X/'A_spectrum_log_density')
fig=plt.figure(figsize=(5.4,6));draw_phase(fig.add_axes([.13,.23,.82,.74]),fig.add_axes([.23,.09,.60,.025]),fig);save(fig,P/'C_PC1_32_phase_heatmap',True)
for linear,suffix in [(True,'linear_UMI'),(False,'log_UMI')]:
    fig,axes=plt.subplots(2,3,figsize=(10.4,6.0))
    for i,(ax,rank) in enumerate(zip(axes.ravel(),SELECTED)):
        draw_info(ax,rank,linear=linear,compact=False)
        if i<3:ax.set_xlabel('')
    information_legend(fig,(.55,.025),fontsize=8)
    fig.subplots_adjust(left=.08,right=.99,bottom=.19,top=.98,wspace=.4,hspace=.32)
    save(fig,(P if linear else X)/f'D_selected_PC_information_{suffix}')
    fig,ax=plt.subplots(figsize=(5.5,4.1))
    for rank in SELECTED:draw_info(ax,rank,metric='cumulative',linear=linear,compact=False)
    ax.set_ylabel('Cumulative information above null (nats)');ax.set_ylim(0,14);ax.set_yticks([0,4,8,12]);ax.legend(loc='lower right',ncol=2,frameon=False)
    fig.subplots_adjust(left=.15,right=.98,bottom=.18,top=.97);save(fig,X/f'D_cumulative_information_{suffix}')
fig=plt.figure(figsize=(13.2,7.0));draw_pathway(fig.add_axes([.28,.15,.65,.82]),fig.add_axes([.948,.2,.012,.65]),fig);save(fig,P/'E_PC1_32_pathway_enrichment',True)

# Reconcile every source family rather than treating rendered image agreement
# as evidence of numerical agreement.
assert len(calls)==136 and len(counts)==28 and (counts.loc[counts.target_umi.lt(881),'n']==5).all()
assert np.array_equal(phasegrid.index,np.arange(1,33)) and prob.shape==(32,1200)
assert np.all(np.diff(prob,axis=1)>=-1e-10) and np.all(np.diff(countcurve.monotone_mean)>=-1e-10)
assert np.allclose(u,countcurve.U) and np.allclose(prob.sum(0),countcurve.monotone_mean,atol=1e-10)
assert (cutoff.cutoff>cutoff.mp_edge).all() and calls.set_index('matrix_id').loc['original_full','n_gap']==32
assert len(e)==1979 and int(call.n_gap)==22 and int((e>call.mp_edge).sum())==58
assert int(spec.classification.eq('uncertain').sum())==36 and tail_bins[-1]>e.max()
assert np.allclose(np.sort(e[e<=call.mp_edge]),qq.empirical_quantile)
assert abs(np.sqrt(np.mean(np.log(qq.empirical_quantile/qq.mp_quantile)**2))-fit.qq_rmse_log)<1e-12
assert q.shape==(20,32) and supported.sum()==88 and len(enrichment)==625*32
assert np.isfinite(q).all() and ((q>=0)&(q<=1)).all()
assert set(information['rank'])==set(SELECTED) and len(information)==28*6
assert len(smooth)==1200*6 and np.isfinite(smooth[['U','increment','cumulative']]).all().all()
assert np.allclose(info_curves.information_raw_smooth-info_curves.null_mean_smooth,info_curves.information_excess_smooth,atol=1e-12)
assert (noise.null_mean>0).all() and transition.left_censored.sum()==3
assert rows.first_supported_PC.is_monotonic_increasing
count_metrics=dict(degree=5,parameterization='Nondecreasing Bernstein coefficients in scaled log UMI',
    maximum_difference_from_panel_C=float(np.max(abs(smoothcount-countcurve.monotone_mean))),
    weighted_RMSE_to_accepted_depth_means=float(np.sqrt(objective(result.x)/weights.sum())),
    minimum_fine_grid_increment=float(np.diff(smoothcount).min()),endpoint=float(smoothcount[-1]))
facts=dict(all_numeric_checks_passed=True,n_cells=5868,n_HVGs=2000,original_median_HVG_UMI=881,
    n_matrices=136,n_depths=28,lower_depth_replicates=5,original_endpoint_replicates=1,
    full_depth_conservative_spikes=32,displayed_target_UMI=400,displayed_observed_UMI=float(call.U),
    displayed_MP_edge=float(call.mp_edge),displayed_conservative_cutoff=float(call.gap_cutoff),
    displayed_positive_eigenvalues=len(e),displayed_conservative_spikes=22,displayed_uncertain_eigenvalues=36,
    maximum_displayed_eigenvalue=float(e.max()),MP_fit_parameters_unchanged=True,MP_QQ_log_RMSE=float(fit.qq_rmse_log),
    panel_C_unchanged=True,panel_C_sums_to_original_count_curve=True,
    panel_B_count_is_smoother_summary_not_exact_panel_C_sum=True,count_fit=count_metrics,
    conservative_cutoff_hidden_but_calls_unchanged=True,selected_information_PCs=SELECTED,
    information_measurements_and_excess_fits_unchanged=True,information_main_axes='linear UMI and logarithmic raw-information y axis',
    noise_baseline='Mean100 row-permutation information per matrix; means across thinnings; smooth with lambda0.1',
    transitions=transition.reset_index().to_dict(orient='records'),
    finite_information_plateau_established=False,information_reference='Original full881-UMI, unscaled log1pCP10K rank8 PCA; overlapping molecules',
    enrichment_method='Top50 signed loading-tail over-representation, not preranked GSEA',
    n_displayed_pathways=20,n_all_supported_pathways=138,n_enrichment_tests=20000,
    displayed_supported_cells_in_source=88,pathway_grid_and_significance_outlines_removed=True,
    pathway_order='Earliest conservatively supported PC, then smaller q at that PC; PC1–5 first',
    spectrum_scale='x linear through3, then 3+log(x/3); density in original eigenvalue units; confident-spike rug',
    render_checks=checks)
(W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'manifest.json').write_text(json.dumps(dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),canonical_root=str(ROOT),sources=sources,revision=2,
    changed=['A/B swapped; A hybrid linear/log spectrum plus QQ','B hides conservative cutoff and uses smooth monotone degree5 count trend','D raw-information log scale, empirical permutation baseline and spectral50% markers','E warm sequential palette, no grid or significance boxes, earliest-supported-PC ordering'],
    unchanged=['MP fit parameters and spectra','Conservative cutoff and individual spike calls','Panel C data and rendering','Information measurements, reference and excess fits','Pathway p/q values and20 displayed pathway identities']),indent=2)+'\n')
print(json.dumps(facts,indent=2),flush=True)
