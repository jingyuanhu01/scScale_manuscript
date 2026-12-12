#!/usr/bin/env python3
"""Clean MP-edge, density, and QQ panels without titles or annotations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FixedLocator, FixedFormatter

P=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tcell_conservative_mp_edge_20261105')
W=P/'clean_400'; T=W/'tables'; F=W/'figures'
D=pd.read_csv(P/'tables/matrix_edges.csv')
G=pd.read_csv(P/'tables/edge_depth_summary.csv')
C=pd.read_csv(P/'tables/edge_curve.csv')
A=pd.read_csv(T/'fit_diagnostics.csv').set_index('matrix_id')
S=pd.read_csv(T/'spectrum_calls.csv.gz')
Q=pd.read_csv(T/'qq.csv.gz'); M=pd.read_csv(T/'mp_density.csv.gz')
IDENT='u0400_r1'
r=A.loc[IDENT]; s=S.loc[S.matrix_id.eq(IDENT)]; q=Q.loc[Q.matrix_id.eq(IDENT)]; m=M.loc[M.matrix_id.eq(IDENT)]
BLUE='#287d9b'; GRAY='#b4bfc6'; INK='#34434e'; ORANGE='#c57834'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
    'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'savefig.facecolor':'white','legend.fontsize':8.5})

def edge(ax):
    ax.scatter(D.U,D.raw_edge,s=12,c=GRAY,alpha=.8,lw=0,zorder=1,label='scScale estimates')
    ax.scatter(G.U,np.exp(G.log_edge_median),s=19,facecolors='white',edgecolors=BLUE,lw=.7,zorder=3)
    ax.plot(C.U,C.smooth_mp_edge,color=BLUE,lw=2,zorder=4,label='Smoothed MP edge')
    ax.set_xscale('log'); ax.set_xlim(43,925)
    ax.set_xticks([50,100,200,400,800]); ax.xaxis.set_major_formatter(ScalarFormatter()); ax.minorticks_off()
    ax.set_xlabel('Median HVG UMIs/cell'); ax.set_ylabel('MP upper edge')
    ax.set_ylim(1.95,2.40)
    ax.legend(frameon=False,loc='upper right',handlelength=1.8)

eigenvalues=s.eigenvalue.to_numpy()
spike_values=s.loc[s.classification.eq('conservative_spike'),'eigenvalue'].to_numpy()
# Log-spaced bins cover every eigenvalue. Including both cutoffs prevents a
# histogram bin from mixing bulk, borderline, and conservative components.
bins=np.unique(np.r_[np.geomspace(eigenvalues.min()*.9,eigenvalues.max()*1.1,76),
    r.smooth_mp_edge,r.conservative_cutoff])
hist_counts=np.histogram(eigenvalues,bins)[0]
spike_hist_counts=np.histogram(spike_values,bins)[0]
hist_density=hist_counts/len(eigenvalues)/np.diff(bins)
spike_hist_density=spike_hist_counts/len(eigenvalues)/np.diff(bins)
bulk_fraction=r.n_bulk/len(eigenvalues)
pd.DataFrame(dict(bin_left=bins[:-1],bin_right=bins[1:],count_all=hist_counts,
    count_conservative=spike_hist_counts,density_all=hist_density,
    density_conservative=spike_hist_density)).to_csv(T/'full_distribution_histogram.csv',index=False)

def density(ax):
    ax.stairs(hist_density,bins,color=GRAY,fill=True,alpha=.85,lw=.4,label='Eigenvalues')
    ax.stairs(spike_hist_density,bins,color=ORANGE,fill=True,alpha=.85,lw=.6,label='Spikes')
    positive=m.density.gt(0)
    # The histogram uses all positive eigenvalues as its denominator, so the
    # MP bulk component must have mass n_bulk / p_positive on that same scale.
    ax.plot(m.loc[positive,'eigenvalue'],m.loc[positive,'density']*bulk_fraction,
        color=BLUE,lw=2,label='MP fit')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(bins[0],bins[-1])
    ax.set_ylim(hist_density[hist_density>0].min()*.45,
        max(hist_density.max(),m.density.max()*bulk_fraction)*1.45)
    ticks=[v for v in [.1,.2,.5,1,2,5,10,20,50,100] if bins[0]<=v<=bins[-1]]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FixedFormatter([f'{v:g}' for v in ticks]))
    ax.minorticks_off()
    ax.set_xlabel('Eigenvalue'); ax.set_ylabel('Density')
    ax.legend(frameon=False,loc='upper right',handlelength=1.8)

def qq(ax):
    limits=(min(q.mp_quantile.min(),q.empirical_quantile.min())*.88,
        max(q.mp_quantile.max(),q.empirical_quantile.max())*1.1)
    ax.plot(limits,limits,color=INK,lw=.9,ls='--',zorder=1)
    ax.scatter(q.mp_quantile,q.empirical_quantile,color=BLUE,s=5,lw=0,alpha=.7,zorder=2,rasterized=True)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(*limits); ax.set_ylim(*limits)
    ticks=[.1,.2,.5,1,2]
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_major_locator(FixedLocator(ticks)); axis.set_major_formatter(FixedFormatter(['0.1','0.2','0.5','1','2']))
    ax.minorticks_off(); ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel('MP quantile'); ax.set_ylabel('Empirical bulk quantile')

def spectrum(ax):
    ax.plot(s['rank'],s.eigenvalue,color=GRAY,lw=1)
    spike=s.classification.eq('conservative_spike')
    borderline=s.classification.eq('borderline')
    ax.scatter(s.loc[spike,'rank'],s.loc[spike,'eigenvalue'],s=8,c=ORANGE,lw=0,label='Spikes')
    ax.scatter(s.loc[borderline,'rank'],s.loc[borderline,'eigenvalue'],s=9,facecolors='white',edgecolors=ORANGE,lw=.7)
    ax.axhline(r.smooth_mp_edge,color=BLUE,ls='--',lw=1.2,label='Smoothed MP edge')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Eigenvalue rank'); ax.set_ylabel('Eigenvalue')
    ax.set_xlim(.9,2300); ax.legend(frameon=False,loc='upper right',handlelength=1.8)

def save(fig,name):
    # Only axis labels, tick labels, and compact legends; no titles, callouts, or figure text.
    assert not fig.texts and all(not ax.texts and not ax.get_title() for ax in fig.axes)
    for ext in ['png','pdf','svg']:
        fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12.2,3.6),gridspec_kw={'width_ratios':[1.1,1,1]})
edge(axes[0]); density(axes[1]); qq(axes[2])
fig.subplots_adjust(left=.065,right=.99,bottom=.20,top=.98,wspace=.35)
save(fig,'mp_edge_and_fit_400')
fig,ax=plt.subplots(figsize=(4.5,3.6)); edge(ax)
fig.subplots_adjust(left=.17,right=.98,bottom=.2,top=.98); save(fig,'mp_edge_clean')
fig,axes=plt.subplots(1,3,figsize=(11.8,3.6))
spectrum(axes[0]); density(axes[1]); qq(axes[2])
fig.subplots_adjust(left=.065,right=.99,bottom=.20,top=.98,wspace=.35)
save(fig,'spectrum_density_qq_400')
fig,ax=plt.subplots(figsize=(4.8,3.8)); density(ax)
fig.subplots_adjust(left=.17,right=.98,bottom=.20,top=.98); save(fig,'eigenvalue_distribution_400')

checks=[]
for ident,row in A.iterrows():
    a=S.loc[S.matrix_id.eq(ident)]; b=Q.loc[Q.matrix_id.eq(ident)]; c=M.loc[M.matrix_id.eq(ident)]
    assert len(a)==row.p_positive and np.all(a.eigenvalue>0) and np.all(np.diff(a.eigenvalue)<=0)
    assert int((a.eigenvalue>row.smooth_mp_edge).sum())==row.n_above_edge
    assert int((a.eigenvalue>row.conservative_cutoff).sum())==row.n_conservative
    assert row.n_conservative+row.n_borderline==row.n_above_edge
    assert len(b)==row.n_bulk
    assert np.allclose(np.sort(a.loc[a.classification.eq('bulk'),'eigenvalue']),b.empirical_quantile)
    assert np.isclose(row.smooth_tau2*(1+np.sqrt(row.c_X))**2,row.smooth_mp_edge,rtol=1e-12)
    area=np.trapezoid(c.density,c.eigenvalue); assert abs(area-1)<.005
    rmse=np.sqrt(np.mean(np.log(b.empirical_quantile/b.mp_quantile)**2))
    assert abs(rmse-row.qq_rmse_log)<1e-10
    assert b.mp_quantile.min()>=row.mp_lower and b.mp_quantile.max()<=row.smooth_mp_edge
    checks.append(dict(matrix_id=ident,density_area=float(area),qq_rmse_log=float(rmse)))
assert len(A)==5 and (A.target_umi==400).all() and (A.n==5868).all() and (A.p_original==2000).all()
assert len(D)==131 and len(G)==27
assert D.raw_edge.min()>1.95 and D.raw_edge.max()<2.4
assert hist_counts.sum()==len(eigenvalues)
assert spike_hist_counts.sum()==r.n_conservative
assert np.isclose(np.sum(hist_density*np.diff(bins)),1,rtol=1e-12)
assert np.isclose(np.sum(spike_hist_density*np.diff(bins)),r.n_conservative/len(eigenvalues),rtol=1e-12)
assert bins[0]<eigenvalues.min() and bins[-1]>eigenvalues.max()
facts=dict(all_numeric_checks_passed=True,displayed_replicate=IDENT,
    displayed_diagnostics=r.to_dict(),replicate_checks=checks,
    plot_depth_ticks=[50,100,200,400,800],plot_annotations_removed=True,
    existing_smooth_curve_unchanged=True,conservative_margin_retained_for_calls=.02,
    qq_bulk_rule='positive eigenvalues <= smooth MP edge; excludes borderline and conservative spikes',
    histogram_positive_eigenvalues=int(hist_counts.sum()),histogram_conservative_spikes=int(spike_hist_counts.sum()),
    histogram_integral=float(np.sum(hist_density*np.diff(bins))),
    maximum_eigenvalue=float(eigenvalues.max()),histogram_xmax=float(bins[-1]),
    density_model_mass=float(bulk_fraction),full_distribution_not_truncated=True)
(W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'figure_caption.txt').write_text(
    'Smoothed MP upper edge across T-cell HVG UMI depth (left), with the full positive-eigenvalue distribution and fitted MP bulk (middle), and a bulk QQ plot (right) at target 400 HVG UMIs/cell. '
    f'The displayed thinning is preselected replicate 1, with observed median {r.U:g} HVG UMIs/cell. '
    'All panels use the original 5,868 cells and frozen 2,000-HVG panel. '
    'Gray edge points are native scScale estimates; open circles mark depth medians; the blue curve is the unchanged cross-validated smooth MP edge. '
    'The density and QQ model retains p_positive/n and sets tau^2=edge/(1+sqrt(p_positive/n))^2. '
    'The full-distribution histogram includes every positive eigenvalue, with conservative spikes highlighted orange. Both density axes use log scales. Histogram density is count/(all positive eigenvalues × bin width); the theoretical MP bulk density is weighted by the fraction of eigenvalues in the bulk. No tail is truncated. '
    'Bulk is the positive spectrum at or below the smoothed edge; QQ diagnostics remain conditional on this selection. '
    'Five new independent molecular thinnings at target 400 are retained, but the main figure displays replicate 1 without choosing the best fit. '
    'The 2% conservative margin remains in spike-call tables and the supplementary spectrum; it is not added to the MP bulk model. '
    'The 441 target remains an ordinary input observation in the existing smoother, with no tick, highlighting, or separate display panel.\n')
print(json.dumps(facts,indent=2),flush=True)
