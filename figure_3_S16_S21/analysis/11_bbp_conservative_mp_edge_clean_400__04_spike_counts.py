#!/usr/bin/env python3
"""Plot exact spike counts with molecular-thinning mean and sample SD."""
from pathlib import Path
import hashlib, json, runpy
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
P=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
W=P/'clean_400'; T=W/'tables'; F=W/'figures'
OLD=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
# Regenerate the requested full-distribution versions of the preceding figures,
# then reuse exactly the same density panel and house style below.
render=runpy.run_path(str(W/'code/03_clean_plot.py'))
save=render['save']; density=render['density']
BLUE=render['BLUE']; ORANGE=render['ORANGE']

cols=['matrix_id','target_umi','U','replicate','mp_edge','conservative_cutoff','n_edge','n_conservative','n_borderline']
old=pd.read_csv(P/'tables/spike_counts.csv')[cols]
new=pd.read_csv(T/'fit_diagnostics.csv').rename(columns={'smooth_mp_edge':'mp_edge','n_above_edge':'n_edge'})[cols]
D=pd.concat([old,new],ignore_index=True).sort_values(['target_umi','replicate']).reset_index(drop=True)
D['design']=np.where(D.target_umi.eq(400),'independent thinning at target 400',
    np.where(D.matrix_id.eq('original_full'),'unique original matrix','original nested thinning sweep'))
assert D.matrix_id.is_unique and len(D)==136
D.to_csv(T/'spike_counts_with_400.csv',index=False)
G=D.groupby('target_umi',sort=True).agg(U=('U','mean'),n=('matrix_id','size'),
    edge_mean=('n_edge','mean'),edge_sd=('n_edge','std'),edge_min=('n_edge','min'),edge_max=('n_edge','max'),
    conservative_mean=('n_conservative','mean'),conservative_sd=('n_conservative','std'),
    conservative_min=('n_conservative','min'),conservative_max=('n_conservative','max')).reset_index()
G.to_csv(T/'spike_count_depth_summary.csv',index=False)

def count_panel(ax):
    replicated=G.n.gt(1)
    for column,prefix,color,ls,label in [
        ('n_edge','edge',BLUE,(0,(4,2)),'Smoothed MP edge'),
        ('n_conservative','conservative',ORANGE,'-','MP edge × 1.02')]:
        mean=G[f'{prefix}_mean']; sd=G[f'{prefix}_sd']
        # Do not create an uncertainty band for the single full-depth matrix.
        ax.fill_between(G.loc[replicated,'U'],(mean-sd)[replicated],(mean+sd)[replicated],
            color=color,alpha=.15,lw=0,zorder=1)
        a=D.loc[D.matrix_id.ne('original_full')]
        ax.scatter(a.U,a[column],s=10,color=color,alpha=.28,lw=0,zorder=2)
        ax.plot(G.U,mean,color=color,ls=ls,lw=1.8,label=label,zorder=3)
        ax.scatter(G.loc[replicated,'U'],mean[replicated],s=11,color=color,lw=0,zorder=4)
        ax.scatter(G.loc[~replicated,'U'],mean[~replicated],s=24,marker='D',color=color,lw=0,zorder=4)
    ax.set_xscale('log'); ax.set_xlim(43,925); ax.set_xticks([50,100,200,400,800])
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.minorticks_off()
    ax.set_ylim(0,110); ax.yaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.set_xlabel('Median HVG UMIs/cell'); ax.set_ylabel('Number of spikes')
    ax.legend(frameon=False,loc='upper left',handlelength=2.2)

fig,ax=plt.subplots(figsize=(4.8,3.8)); count_panel(ax)
fig.subplots_adjust(left=.15,right=.98,bottom=.20,top=.98); save(fig,'spike_count_vs_umi')
fig,axes=plt.subplots(1,2,figsize=(9.3,3.8)); count_panel(axes[0]); density(axes[1])
fig.subplots_adjust(left=.075,right=.99,bottom=.20,top=.98,wspace=.30)
save(fig,'spike_counts_and_full_spectrum_400')

# Recompute both definitions directly from saved eigenvalues for every matrix.
spectra=pd.concat([pd.read_csv(OLD/'tables/dense_spectra.csv.gz')[['matrix_id','eigenvalue']],
    pd.read_csv(T/'spectra_400.csv.gz')[['matrix_id','eigenvalue']]],ignore_index=True)
by_matrix={key:z.eigenvalue.to_numpy() for key,z in spectra.groupby('matrix_id')}
for row in D.itertuples():
    e=by_matrix[row.matrix_id]
    assert int((e>row.mp_edge).sum())==row.n_edge
    assert int((e>row.mp_edge*1.02).sum())==row.n_conservative
    assert row.n_edge-row.n_conservative==row.n_borderline
    assert np.isclose(row.conservative_cutoff/row.mp_edge,1.02,rtol=1e-12)
for row in G.itertuples():
    a=D.loc[D.target_umi.eq(row.target_umi)]
    for col,prefix in [('n_edge','edge'),('n_conservative','conservative')]:
        assert np.isclose(a[col].to_numpy().mean(),getattr(row,f'{prefix}_mean'))
        if len(a)>1:
            assert np.isclose(np.std(a[col].to_numpy(),ddof=1),getattr(row,f'{prefix}_sd'))
        else:
            assert np.isnan(getattr(row,f'{prefix}_sd'))
assert len(G)==28 and (G.loc[G.target_umi.lt(881),'n']==5).all()
assert G.loc[G.target_umi.eq(881),'n'].iloc[0]==1
full=D.loc[D.matrix_id.eq('original_full')].iloc[0]
facts=dict(all_numeric_checks_passed=True,n_matrices=len(D),n_depths=len(G),
    lower_depth_replicates=5,unique_original_endpoint=True,
    uncertainty='Mean ± sample SD across five molecular thinnings, not a confidence interval.',
    counts='Exact observed counts; mean-connecting lines only, with no further smoothing or monotonicity constraint.',
    n_spikes_at_881=dict(smoothed_edge=int(full.n_edge),conservative_2pct=int(full.n_conservative)),
    count_rules=['eigenvalue > smooth MP edge','eigenvalue > 1.02 * smooth MP edge'],
    source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in [
        P/'tables/spike_counts.csv',T/'fit_diagnostics.csv',OLD/'tables/dense_spectra.csv.gz',T/'spectra_400.csv.gz']})
(W/'spike_count_validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'spike_count_caption.txt').write_text(
    'Number of spikes versus median HVG UMIs/cell in the fixed 5,868-cell, 2,000-HVG T-cell dataset. '
    'Blue dashed: eigenvalues above the smoothed MP edge. Orange solid: eigenvalues above 1.02 times that edge. '
    'Small points show individual molecular thinnings; lines connect depth-wise means; shaded bands show ±1 sample SD, not confidence intervals. '
    'There are five thinnings at each of 27 lower-depth targets and one unique original endpoint at 881 UMI, which has no replicate uncertainty band. '
    'The existing 27-level sweep is augmented with the five new independent target-400 thinnings. Those five matrices were not used to refit the edge. '
    'Counts are exact threshold exceedances and are not forced to increase monotonically. UMI ticks are ordinary round values; 441 has no special emphasis. '
    'The accompanying full distribution is the preselected target-400 replicate with observed median 402 UMI. All 1,979 positive eigenvalues, including all 48 conservative spikes, enter the histogram. '
    'The density is normalized by all positive eigenvalues and original-scale bin widths despite logarithmic axes. The MP bulk component is weighted by its 1,921/1,979 mass. '
    'No upper spectral tail is cut off. The 2% margin is an operational conservative rule, not a calibrated significance or FDR threshold.\n')
print(json.dumps(facts,indent=2),flush=True)
