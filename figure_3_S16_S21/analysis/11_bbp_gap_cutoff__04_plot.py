#!/usr/bin/env python3
"""Count and render the smooth, MP-constrained spectral-gap cutoff."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter,MaxNLocator

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_gap_cutoff_20261105'; T=W/'tables'; F=W/'figures'
P=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
OLD=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
D=pd.read_csv(T/'matrix_cutoffs.csv')
C=pd.read_csv(T/'cutoff_curves.csv',dtype={'rule':str}); C=C.loc[C.rule.eq('99')]
G=pd.read_csv(T/'depth_cutoffs.csv',dtype={'rule':str}); G=G.loc[G.rule.eq('99')]
S=pd.concat([pd.read_csv(OLD/'tables/dense_spectra.csv.gz')[['matrix_id','rank','eigenvalue']],
    pd.read_csv(P/'clean_400/tables/spectra_400.csv.gz')],ignore_index=True)
groups={key:z.sort_values('rank') for key,z in S.groupby('matrix_id')}
rows=[]; memberships=[]
variants=['99','975','95','99a','99b']+[f'loo{i}' for i in range(1,6)]
for r in D.itertuples():
    a=groups[r.matrix_id]; e=a.eigenvalue.to_numpy()
    assert len(e)==r.p_positive and int((e>r.mp_edge).sum())==r.n_mp
    data=dict(matrix_id=r.matrix_id,target_umi=r.target_umi,U=r.U,replicate=r.replicate,
        mp_edge=r.mp_edge,gap_cutoff=r.smooth_cutoff_99,n_mp=r.n_mp,raw_k=r.raw_k_99,
        raw_cutoff=r.raw_cutoff_99)
    for suffix in variants:
        cutoff=getattr(r,'smooth_cutoff_'+suffix)
        assert cutoff>r.mp_edge
        data['n_'+suffix]=int((e>cutoff).sum())
        assert data['n_'+suffix]<=r.n_mp
    data['n_gap']=data['n_99']; data['n_uncertain']=r.n_mp-data['n_gap']; rows.append(data)
    b=a.copy(); b['mp_edge']=r.mp_edge; b['gap_cutoff']=r.smooth_cutoff_99
    b['classification']=np.where(e>r.smooth_cutoff_99,'gap_supported_spike',np.where(e>r.mp_edge,'uncertain','bulk'))
    memberships.append(b)
N=pd.DataFrame(rows); A=pd.concat(memberships,ignore_index=True)
N.to_csv(T/'spike_counts.csv',index=False); A.to_csv(T/'spike_membership.csv.gz',index=False)
summary=N.groupby('target_umi').agg(U=('U','mean'),n=('matrix_id','size'),mp_mean=('n_mp','mean'),mp_sd=('n_mp','std'),
    gap_mean=('n_gap','mean'),gap_sd=('n_gap','std'),gap_min=('n_gap','min'),gap_max=('n_gap','max'),
    uncertain_mean=('n_uncertain','mean'),raw_mean=('raw_k','mean'),raw_sd=('raw_k','std'),
    q95_mean=('n_95','mean'),q975_mean=('n_975','mean')).reset_index()
summary.to_csv(T/'spike_depth_summary.csv',index=False)

BLUE='#287d9b'; GRAY='#aebbc4'; INK='#34434e'; ORANGE='#c57834'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,
    'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':8.5})

def depthaxis(ax):
    ax.set_xscale('log'); ax.set_xlim(43,925); ax.set_xticks([50,100,200,400,800]); ax.minorticks_off()
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.set_xlabel('Median HVG UMIs/cell')

def cutoff_panel(ax):
    ax.fill_between(C.U,C.mp_edge,C.cutoff,color=ORANGE,alpha=.10,lw=0)
    ax.scatter(D.U,D.raw_cutoff_99,s=11,c=GRAY,alpha=.75,lw=0,label='Individual gap midpoints')
    ax.plot(C.U,C.mp_edge,c=INK,lw=1.3,ls='--',label='Smoothed MP edge')
    ax.plot(C.U,C.cutoff,c=BLUE,lw=2,label='Smoothed gap cutoff')
    depthaxis(ax); ax.set_ylabel('Eigenvalue threshold')
    ax.legend(frameon=False,loc='lower left',handlelength=2)

def count_panel(ax):
    take=summary.n.gt(1)
    ax.plot(summary.U,summary.mp_mean,c=GRAY,lw=1.4,ls='--',label='Above MP edge')
    ax.fill_between(summary.loc[take,'U'],(summary.gap_mean-summary.gap_sd)[take],
        (summary.gap_mean+summary.gap_sd)[take],color=BLUE,alpha=.16,lw=0)
    a=N.loc[N.matrix_id.ne('original_full')]
    ax.scatter(a.U,a.n_gap,s=11,c=BLUE,alpha=.3,lw=0)
    ax.plot(summary.U,summary.gap_mean,c=BLUE,lw=2,label='Gap-supported spikes')
    ax.scatter(summary.loc[take,'U'],summary.loc[take,'gap_mean'],s=12,c=BLUE,lw=0)
    ax.scatter(summary.loc[~take,'U'],summary.loc[~take,'gap_mean'],s=25,c=BLUE,marker='D',lw=0)
    depthaxis(ax); ax.set_ylabel('Number of spikes'); ax.set_ylim(0,max(N.n_mp)*1.12)
    ax.yaxis.set_major_locator(MaxNLocator(6,integer=True)); ax.legend(frameon=False,loc='upper left')

def spectrum_panel(ax,id):
    s=A.loc[A.matrix_id.eq(id)]; r=N.loc[N.matrix_id.eq(id)].iloc[0]
    ax.plot(s['rank'],s.eigenvalue,c=GRAY,lw=.8)
    for category,color,label in [('uncertain',ORANGE,'Uncertain'),('gap_supported_spike',BLUE,'Gap-supported')]:
        take=s.classification.eq(category)
        ax.scatter(s.loc[take,'rank'],s.loc[take,'eigenvalue'],s=10,c=color,lw=0,label=label,zorder=3)
    ax.axhspan(r.mp_edge,r.gap_cutoff,color=ORANGE,alpha=.10,lw=0)
    ax.axhline(r.mp_edge,c=INK,ls='--',lw=1,label='MP edge')
    ax.axhline(r.gap_cutoff,c=BLUE,lw=1.5,label='Gap cutoff')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.9,2200)
    ax.set_xlabel('Eigenvalue rank'); ax.set_ylabel('Eigenvalue')
    ax.legend(frameon=False,loc='upper right',handlelength=1.8)

def gap_panel(ax,id):
    d=pd.read_csv(T/'gap_diagnostics.csv.gz'); d=d.loc[d.matrix_id.eq(id)]
    above=d.eligible
    ax.plot(d['rank'],d.gap/d.noise_gap_q99,c=GRAY,lw=.9)
    ax.scatter(d.loc[above,'rank'],(d.gap/d.noise_gap_q99)[above],c=BLUE,s=12,lw=0)
    ax.axhline(1,c=INK,ls='--',lw=1)
    selected=int(N.loc[N.matrix_id.eq(id),'raw_k'].iloc[0])
    k=d.loc[d['rank'].eq(selected)].iloc[0]
    ax.scatter([selected],[k.gap/k.noise_gap_q99],s=45,marker='D',c=ORANGE,zorder=4)
    ax.set_yscale('log'); ax.set_xlim(0,120); ax.set_xlabel('Gap after eigenvalue rank')
    ax.set_ylabel('Observed gap / noise benchmark')

def save(fig,name):
    assert not fig.texts and all(not ax.texts and not ax.get_title() for ax in fig.axes)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(9.5,3.8)); cutoff_panel(axes[0]); count_panel(axes[1])
fig.subplots_adjust(left=.08,right=.99,bottom=.2,top=.98,wspace=.30); save(fig,'smoothed_gap_cutoff_and_counts')
fig,ax=plt.subplots(figsize=(4.8,3.8)); count_panel(ax)
fig.subplots_adjust(left=.15,right=.98,bottom=.2,top=.98); save(fig,'gap_supported_spike_count')
fig,axes=plt.subplots(2,2,figsize=(9.3,7.2))
for j,id in enumerate(['u0400_r1','original_full']):
    spectrum_panel(axes[0,j],id); gap_panel(axes[1,j],id)
fig.subplots_adjust(left=.09,right=.99,bottom=.10,top=.98,hspace=.32,wspace=.30)
save(fig,'gap_diagnostics_400_and_881')

# Numerical checks, including fit complexity and replicate-path sensitivity.
assert len(N)==136 and len(summary)==28 and (summary.loc[summary.target_umi.lt(881),'n']==5).all()
assert summary.iloc[-1]['n']==1 and (C.cutoff>C.mp_edge).all()
cv=pd.read_csv(T/'smoothing_cv.csv',dtype={'rule':str}); primary=cv.loc[cv.rule.eq('99')]
best=primary.loc[primary.minimum_cv].iloc[0]; selected=primary.loc[primary.selected].iloc[0]
assert selected.df==primary.loc[primary.mse.le(best.mse+best.se),'df'].min()
assert (N.n_gap<=N.n_mp).all() and (N.n_uncertain>=0).all()
loo=np.column_stack([N[f'n_loo{i}'].to_numpy() for i in range(1,6)])
mc=np.column_stack([N.n_99a,N.n_99b])
full=N.loc[N.matrix_id.eq('original_full')].iloc[0]
display=N.loc[N.matrix_id.eq('u0400_r1')].iloc[0]
facts=dict(all_numeric_checks_passed=True,n_matrices=len(N),n_depths=len(summary),
    rule='eigenvalue > smoothed gap cutoff, with cutoff strictly above unchanged smoothed MP edge',
    selected_spline_df=float(selected.df),original_881=full.to_dict(),displayed_400=display.to_dict(),
    maximum_leave_one_thinning_out_count_change=int(np.max(np.abs(loo-N.n_gap.to_numpy()[:,None]))),
    median_leave_one_thinning_out_count_change=float(np.median(np.abs(loo-N.n_gap.to_numpy()[:,None]))),
    maximum_monte_carlo_half_count_change=int(np.max(np.abs(mc-N.n_gap.to_numpy()[:,None]))),
    count_reduction_range=[int(N.n_uncertain.min()),int(N.n_uncertain.max())],
    q95_smoothing_crosses_q99=bool((N.n_95<N.n_gap).any()),
    lowest_depth=summary.iloc[0].to_dict(),
    caution='99th percentile is a fitted Gaussian-Wishart maximum-gap calibration; not an RNA FDR guarantee. Smoothing may move the cutoff relative to an individual realization\'s raw gap.')
(W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'figure_caption.txt').write_text(
    'Conservative T-cell spike selection using a smoothed spectral-gap cutoff above the unchanged MP edge. '
    'Noise gaps are calibrated from 2,000 real Wishart simulations at each of four positive dimensions, rescaled to each fitted MP scale. '
    'The benchmark is the 99th percentile of the maximum adjacent gap among the first 150 ranks. '
    'Each matrix contributes the geometric midpoint of its last qualifying gap whose midpoint is above the MP edge. '
    'The cutoff equals MP edge plus exp(f(log U)), where f smooths depth-wise median log positive gap-midpoint excess. '
    'Effective degrees of freedom are selected by leave-one-depth-out cross-validation with the one-standard-error rule. '
    'The shaded threshold region contains uncertain components, not a confidence interval or reclassified MP bulk. '
    'Counts are exact exceedances of the smoothed cutoff. Points show molecular thinnings and the blue band shows mean ± sample SD; the original endpoint is unique. '
    'The two diagnostic columns are target 400 (402 observed) and original 881 UMI. Orange diamonds identify the raw selected gap; the final smooth cutoff can differ from an individual raw midpoint. '
    'The fixed panel has 2,000 HVGs and 5,868 cells. Calibration is conditional on the ideal MP/Wishart noise model and is not empirical RNA FDR control.\n')
print(json.dumps(facts,indent=2),flush=True)
