#!/usr/bin/env python3
"""A reproducible 2% conservative margin on a smooth MP edge."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import ScalarFormatter

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
OLD=ROOT/'jingyuan/tcell_smoothed_mp_edge_20261029'
W=ROOT/'jingyuan/tcell_conservative_mp_edge_20261105'
T=W/'tables';F=W/'figures'
D=pd.read_csv(T/'matrix_edges.csv');G=pd.read_csv(T/'edge_depth_summary.csv');C=pd.read_csv(T/'edge_curve.csv')
S=pd.read_csv(OLD/'tables/dense_spectra.csv.gz')
rows=[];candidates=[]
for r in D.itertuples():
    s=S.loc[S.matrix_id.eq(r.matrix_id)].copy();e=s.eigenvalue.to_numpy()
    assert len(s)==r.p_positive and np.all(e>0) and np.all(np.diff(e)<=0)
    assert np.isclose(r.conservative_cutoff,1.02*r.smooth_mp_edge,rtol=1e-13)
    counts=[int((e>r.smooth_mp_edge*(1+m)).sum()) for m in [0,.01,.02,.05]]
    assert counts==sorted(counts,reverse=True)
    assert int((e>r.raw_edge).sum())==r.raw_edge_count
    rows.append(dict(matrix_id=r.matrix_id,target_umi=r.target_umi,U=r.U,replicate=r.replicate,
       mp_edge=r.smooth_mp_edge,conservative_cutoff=r.conservative_cutoff,
       n_edge=counts[0],n_margin_1pct=counts[1],n_conservative=counts[2],n_margin_5pct=counts[3],
       n_borderline=counts[0]-counts[2]))
    s=s.loc[s.eigenvalue.gt(r.smooth_mp_edge),['matrix_id','rank','eigenvalue']]
    s['mp_edge']=r.smooth_mp_edge;s['conservative_cutoff']=r.conservative_cutoff
    s['conservative_spike']=s.eigenvalue>r.conservative_cutoff
    s['classification']=np.where(s.conservative_spike,'conservative_spike','borderline')
    candidates.append(s)
P=pd.DataFrame(rows);B=pd.concat(candidates,ignore_index=True)
P.to_csv(T/'spike_counts.csv',index=False);B.to_csv(T/'candidate_spike_membership.csv.gz',index=False)
summary=P.groupby('target_umi').agg(U=('U','mean'),n=('matrix_id','size'),
    baseline_mean=('n_edge','mean'),baseline_sd=('n_edge','std'),
    conservative_mean=('n_conservative','mean'),conservative_sd=('n_conservative','std'),
    margin_1pct_mean=('n_margin_1pct','mean'),margin_5pct_mean=('n_margin_5pct','mean'),
    borderline_mean=('n_borderline','mean')).reset_index()
summary.to_csv(T/'count_depth_summary.csv',index=False)
full=P.loc[P.matrix_id.eq('original_full')].iloc[0]
full_s=S.loc[S.matrix_id.eq('original_full')].copy()
full_s['mp_edge']=full.mp_edge;full_s['conservative_cutoff']=full.conservative_cutoff
full_s['classification']=np.where(full_s.eigenvalue>full.conservative_cutoff,'conservative_spike',np.where(full_s.eigenvalue>full.mp_edge,'borderline','bulk'))
full_s.to_csv(T/'original_881_spectrum_with_calls.csv',index=False)

BLUE='#287d9b';ORANGE='#c57834';GRAY='#aebcc6';INK='#273743';MUTED='#63737f'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'axes.titlesize':12,
    'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.75,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
fig,ax=plt.subplots(figsize=(8.5,6.2))
thin=D.loc[D.matrix_id.ne('original_full')]
ax.scatter(thin.U,thin.raw_edge,s=15,c=GRAY,alpha=.75,lw=0,zorder=1)
ax.scatter(G.U,np.exp(G.log_edge_median),s=21,facecolors='white',edgecolors=BLUE,lw=.8,zorder=3)
ax.fill_between(C.U,C.smooth_mp_edge,C.conservative_cutoff,color=ORANGE,alpha=.1,lw=0)
ax.plot(C.U,C.smooth_mp_edge,color=BLUE,lw=2.1,zorder=4)
ax.plot(C.U,C.conservative_cutoff,color=ORANGE,lw=2,ls=(0,(5,2.7)),zorder=4)
original=D.loc[D.matrix_id.eq('original_full')].iloc[0]
ax.scatter([881],[original.raw_edge],s=38,marker='D',facecolors='white',edgecolors=INK,lw=1,zorder=5)
ax.set_xscale('log');ax.set_xlim(43,925);ax.set_xticks([45,89,200,441,881]);ax.get_xaxis().set_major_formatter(ScalarFormatter());ax.minorticks_off()
ax.set_xlabel('Median UMIs per cell within the fixed 2,000 HVGs',labelpad=9)
ax.set_ylabel('Eigenvalue threshold');ax.grid(axis='y',alpha=.14)
handles=[Line2D([],[],color=GRAY,marker='o',lw=0,ms=4,label='Individual scScale edge estimates'),
    Line2D([],[],color=BLUE,marker='o',mfc='white',lw=0,ms=4,label='Median estimate at each depth'),
    Line2D([],[],color=BLUE,lw=2,label='Smoothed MP edge'),
    Line2D([],[],color=ORANGE,lw=2,ls='--',label='Conservative cutoff: MP edge × 1.02')]
fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.10,.905),frameon=False,fontsize=8.5,ncol=2,columnspacing=2,labelspacing=.65)
fig.suptitle('T-cell MP edge with conservative spike calling',x=.105,y=.975,ha='left',fontsize=16,fontweight='bold')
fig.text(.105,.924,'5,868 cells · 2,000 fixed HVGs · original counts through 881 UMI/cell',fontsize=9.5,color=MUTED)
fig.subplots_adjust(left=.105,right=.97,top=.795,bottom=.285)
fig.text(.105,.165,f'At 881 UMI/cell: MP edge = {full.mp_edge:.3f}    ·    Spike cutoff = {full.conservative_cutoff:.3f}    ·    Spikes: {int(full.n_edge)} → {int(full.n_conservative)}',fontsize=9.5,color=INK)
fig.text(.105,.103,'27 depth levels: five thinnings per sampled depth; the 881-UMI endpoint is the unique original matrix.',fontsize=8,color=MUTED)
fig.text(.105,.065,'The spline uses cross-validation. Eigenvalues between the blue edge and orange cutoff are borderline.',fontsize=8,color=MUTED)
fig.text(.105,.027,'The 2% margin is a conservative selection rule, not a confidence interval or FDR threshold.',fontsize=8,color=MUTED)
for ext in ['png','pdf','svg']:fig.savefig(F/f'mp_edge_conservative.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12)
plt.close(fig)

# Reconcile every new classification and verify conservative counts against the preceding analysis.
old_counts=pd.read_csv(OLD/'tables/spike_counts.csv').set_index('matrix_id')
assert np.array_equal(P.n_edge,old_counts.loc[P.matrix_id,'smooth_spike_count'].to_numpy())
assert np.array_equal(B.groupby('matrix_id').conservative_spike.sum().reindex(P.matrix_id,fill_value=0).to_numpy(),P.n_conservative)
assert (P.n_conservative<=P.n_edge).all()
assert (np.abs(C.conservative_cutoff/C.smooth_mp_edge-1.02)<1e-12).all()
cv=pd.read_csv(T/'smoothing_cross_validation.csv');chosen=cv.loc[cv.selected].iloc[0];best=cv.loc[cv.minimum_cv].iloc[0]
assert chosen.mse<=best.mse+best.se+1e-14
assert len(D)==131 and len(G)==27 and G.n_replicates.iloc[-1]==1
facts={'all_numeric_checks_passed':True,'n_matrices':131,'n_depths':27,'replicates_per_thinned_depth':5,
    'full_depth_unique':True,'fixed_hvg_count':2000,'maximum_observed_hvg_umi':881,
    'spline_requested_df':float(chosen.df),'spike_margin_fraction':.02,
    'spike_definition':'eigenvalue > 1.02 * smooth MP edge','old_smoothed_edge_counts_reproduced':True,
    'no_conservative_count_exceeds_baseline':True,'original_881':full.to_dict(),
    'lowest_depth_summary':summary.iloc[0].to_dict(),
    'interpretation':'2% separation rule; not calibrated to a p-value, confidence level, or FDR.'}
(W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
sources=[ROOT/'jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/05_scscale_hvg_matrix/05_counts_2000_hvg_genes_by_cells.mtx.gz',OLD/'tables/raw_edge_fits.csv',OLD/'tables/dense_spectra.csv.gz']
manifest={'cohort':'Same 5,868 cells and frozen 2,000 HVGs as prior T-cell analysis','base_counts':'Original full matrix; 881 median HVG UMI/cell, with no reference/query split for MP fitting',
    'reused_measurements':'131 verified spectra and native scScale 0.0.5 fits from 27 levels; smoothed curve refitted from the native estimates.',
    'source_sampling_manifest':str(OLD/'manifest.json'),'sources':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
    'smoothing':'Equal-depth cubic spline of median log native MP edge on log observed UMI; leave-one-depth-out CV with one-SE simplicity rule.',
    'conservative_margin':.02,'sensitivity_margins':[0,.01,.02,.05],'scope':'MP edge and conservative spike calls only; no information or biological-association recalculation.'}
(W/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
(W/'figure_caption.txt').write_text('Smoothed Marchenko–Pastur edge and conservative spike threshold in the original T-cell count matrix. The cohort comprises 5,868 cells and a fixed panel of 2,000 HVGs, with median 881 observed panel UMIs/cell before any reference/query split. Gray points show scScale 0.0.5 estimates across 26 thinned depth levels with five nested molecular-thinning paths. The 881-UMI endpoint is the one unique original matrix. Open circles show per-depth median edge estimates; the original endpoint is marked with a diamond. The blue curve is a cubic smoothing spline of median log edge against log observed depth, selected by leave-one-depth-out cross-validation with the one-standard-error rule. The orange dashed curve is 1.02 times the estimated edge; eigenvalues strictly above this curve are called spikes. The shaded interval contains borderline eigenvalues under this operational definition and is not a confidence interval. The estimated MP bulk edge itself is not shifted. Fixed 1% and 5% margins are retained as sensitivity analyses. Counts are recomputed from the observed spectra and are not forced to be monotone. Molecular thinnings are measurement replicates, not independent donors; original positive-spectrum dimensional conventions are retained.\n')
print(json.dumps(facts,indent=2),flush=True)
