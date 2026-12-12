#!/usr/bin/env python3
"""Monotone rank detectability and coherent spike counts from fixed gap calls."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter,MaxNLocator

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_gap_emergence_20261105'; T=W/'tables'; F=W/'figures'
SRC=ROOT/'jingyuan/tcell_gap_cutoff_20261105'
D=pd.read_csv(SRC/'tables/spike_counts.csv')
S=pd.read_csv(SRC/'tables/spike_membership.csv.gz')
maximum=int(D.n_gap.max()); assert maximum==32
ranks=np.arange(1,maximum+1)
phase=S.loc[S['rank'].le(maximum)].merge(D[['matrix_id','target_umi','U','replicate','n_gap']],on='matrix_id',validate='many_to_one')
phase['detected']=phase.eigenvalue>phase.gap_cutoff
phase['cutoff_ratio']=phase.eigenvalue/phase.gap_cutoff
assert phase.groupby('matrix_id').detected.sum().reindex(D.matrix_id).to_list()==D.n_gap.to_list()
phase.to_csv(T/'rank_spectral_trajectories.csv.gz',index=False)
G=D.groupby('target_umi').agg(U=('U','mean'),n=('matrix_id','size'),raw_mean=('n_gap','mean'),raw_sd=('n_gap','std'),raw_min=('n_gap','min'),raw_max=('n_gap','max')).reset_index().sort_values('U')
targets=G.target_umi.to_numpy(); u=G.U.to_numpy(); lx=np.log(u); weights=G.n.to_numpy()
P=phase.groupby(['rank','target_umi']).agg(U=('U','mean'),n=('matrix_id','size'),raw_detection=('detected','mean'),ratio_mean=('cutoff_ratio','mean'),ratio_sd=('cutoff_ratio','std')).reset_index()
raw=P.pivot(index='rank',columns='target_umi',values='raw_detection').reindex(index=ranks,columns=targets).to_numpy()
fitted=np.vstack([IsotonicRegression(increasing=True,y_min=0,y_max=1).fit_transform(lx,row,sample_weight=weights) for row in raw])
# Common observations and weights preserve rank nesting under isotonic projection.
assert np.all(np.diff(fitted,axis=1)>=-1e-12)
assert np.all(np.diff(fitted,axis=0)<=1e-12)
assert np.allclose(raw.sum(0),G.raw_mean)
k=fitted.sum(0)
G['monotone_mean']=k; G['monotone_majority_count']=(fitted>=.5).sum(0)
G['mean_adjustment']=G.monotone_mean-G.raw_mean
G.to_csv(T/'count_depth_summary.csv',index=False)
mapping={(int(rank),int(target)):fitted[i,j] for i,rank in enumerate(ranks) for j,target in enumerate(targets)}
P['monotone_detection']=[mapping[(int(r.rank),int(r.target_umi))] for r in P.itertuples()]
P.to_csv(T/'rank_phase_summary.csv',index=False)

# PCHIP smoothly interpolates the monotone expected count. Distribute each
# interval's increment across ranks in their fitted proportions. This keeps
# per-rank detection monotone, ranks nested, and their sum exactly equal to K.
count_interpolator=PchipInterpolator(lx,k,extrapolate=False)
def evaluate(log_depth):
    xx=np.atleast_1d(log_depth).astype(float)
    interval=np.clip(np.searchsorted(lx,xx,side='right')-1,0,len(lx)-2)
    total=count_interpolator(xx)
    delta=k[interval+1]-k[interval]
    frac=np.divide(total-k[interval],delta,out=np.zeros_like(total),where=delta>1e-12)
    frac=np.clip(frac,0,1)
    prob=fitted[:,interval]+(fitted[:,interval+1]-fitted[:,interval])*frac[None,:]
    return total,prob

fine_log=np.linspace(lx[0],lx[-1],1200); fine_u=np.exp(fine_log)
fine_k,fine_prob=evaluate(fine_log)
assert np.all(np.diff(fine_k)>=-1e-10)
assert np.all(np.diff(fine_prob,axis=1)>=-1e-10)
assert np.all(np.diff(fine_prob,axis=0)<=1e-10)
assert np.allclose(fine_prob.sum(0),fine_k,atol=1e-10)
assert np.allclose(evaluate(lx)[1],fitted,atol=1e-10)
assert np.all((fine_prob>=-1e-12)&(fine_prob<=1+1e-12))
assert abs(fine_k[-1]-32)<1e-10
pd.DataFrame({'U':fine_u,'monotone_mean':fine_k,'monotone_majority_count':(fine_prob>=.5).sum(0)}).to_csv(T/'monotone_count_curve.csv',index=False)
pd.DataFrame({'rank':np.repeat(ranks,len(fine_u)),'U':np.tile(fine_u,len(ranks)),'monotone_detection':fine_prob.ravel()}).to_csv(T/'monotone_detection_curves.csv.gz',index=False)

# Select all final spikes not yet detected in a majority at the lowest depth.
focus=ranks[(fitted[:,0]<.5)&(fitted[:,-1]>=.5)]
assert len(focus)>0 and np.array_equal(focus,np.arange(focus[0],focus[-1]+1))
selected=np.array(sorted(set([int(focus[0]),20,24,28,int(focus[-1])]))); selected=selected[np.isin(selected,focus)]
crossings=[]
for i,rank in enumerate(ranks):
    row={'rank':int(rank),'focus':bool(rank in focus),'lowest_depth_detection':float(fitted[i,0]),'final_detection':float(fitted[i,-1])}
    for level in [.2,.5,.8]:
        suffix=str(int(level*100)); met=np.flatnonzero(fitted[i]>=level)
        if not len(met): point=np.nan; left=False; first=np.nan
        elif met[0]==0: point=u[0]; first=u[0]; left=True
        else:
            j=int(met[0]); point=float(np.exp(brentq(lambda x:evaluate(x)[1][i,0]-level,lx[j-1],lx[j]))); first=u[j]; left=False
        row['fitted_umi_'+suffix]=point; row['left_censored_'+suffix]=left; row['first_sampled_umi_'+suffix]=first
    majority=raw[i]>=.5
    row['raw_sustained_majority_umi']=next((float(u[j]) for j in range(len(u)) if majority[j:].all()),np.nan)
    row['width_20_80_umi']=row['fitted_umi_80']-row['fitted_umi_20'] if not row['left_censored_20'] else np.nan
    crossings.append(row)
C=pd.DataFrame(crossings); C.to_csv(T/'rank_crossings.csv',index=False)

BLUE='#287d9b'; GRAY='#aebbc4'; INK='#34434e'
PALETTE=['#287d9b','#ad853a','#c57834','#72824f','#ad688c']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':8})
cmap=LinearSegmentedColormap.from_list('gap_detection',['#f5f7f8',BLUE])
xedge=np.exp(np.r_[lx[0]-(lx[1]-lx[0])/2,(lx[:-1]+lx[1:])/2,lx[-1]+(lx[-1]-lx[-2])/2])

def depthaxis(ax):
    ax.set_xscale('log'); ax.set_xlim(43,925); ax.set_xticks([50,100,200,400,800]); ax.minorticks_off()
    ax.xaxis.set_major_formatter(ScalarFormatter()); ax.set_xlabel('Median HVG UMIs/cell')

def count_panel(ax):
    rep=D.loc[D.matrix_id.ne('original_full')]
    ax.scatter(rep.U,rep.n_gap,s=12,c=GRAY,alpha=.7,lw=0,label='Individual thinnings',zorder=2)
    take=G.n.gt(1)
    ax.errorbar(G.loc[take,'U'],G.loc[take,'raw_mean'],yerr=G.loc[take,'raw_sd'],fmt='none',ecolor=GRAY,elinewidth=1,capsize=2,label='Observed mean ± SD',zorder=1)
    ax.plot(fine_u,fine_k,c=BLUE,lw=2,label='Monotone fit',zorder=3)
    ax.scatter([u[-1]],[k[-1]],s=28,marker='D',c=BLUE,lw=0,zorder=4)
    depthaxis(ax); ax.set_ylabel('Number of conservative spikes'); ax.set_ylim(0,36)
    ax.set_yticks([0,10,20,30]); ax.legend(frameon=False,loc='upper left',handlelength=2)

def heatmap(ax,values):
    mesh=ax.pcolormesh(xedge,np.arange(focus[0]-.5,focus[-1]+1.5),values[focus-1],cmap=cmap,vmin=0,vmax=1,shading='flat',rasterized=True)
    depthaxis(ax); ax.set_ylim(focus[-1]+.5,focus[0]-.5)
    ax.set_yticks(selected); ax.set_ylabel('Eigenvalue rank at each depth')
    return mesh

def ratio_panel(ax):
    for rank,color in zip(selected,PALETTE):
        z=P.loc[P['rank'].eq(rank)].sort_values('U'); take=z.n.gt(1)
        ax.fill_between(z.loc[take,'U'],(z.ratio_mean-z.ratio_sd)[take],(z.ratio_mean+z.ratio_sd)[take],color=color,alpha=.11,lw=0)
        ax.plot(z.U,z.ratio_mean,c=color,lw=1.6,label=str(rank))
    ax.axhline(1,color=INK,lw=1,ls='--',zorder=0)
    depthaxis(ax); ax.set_ylabel('Eigenvalue / conservative cutoff')
    ax.legend(frameon=False,title='Rank',loc='upper left',ncol=2,handlelength=1.5,columnspacing=1)

def colorbar(fig,mesh,cax,label):
    cb=fig.colorbar(mesh,cax=cax,orientation='horizontal')
    cb.set_ticks([0,.5,1]); cb.set_label(label,fontsize=9)

def save(fig,name):
    assert not fig.texts and all(not ax.get_title() and not ax.texts for ax in fig.axes)
    for ext in ['png','pdf','svg']: fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

fig=plt.figure(figsize=(9.5,4.35))
gs=fig.add_gridspec(2,2,height_ratios=[1,.045],width_ratios=[1,1.05],left=.08,right=.99,bottom=.19,top=.98,wspace=.35,hspace=.43)
axes=[fig.add_subplot(gs[0,j]) for j in range(2)]
count_panel(axes[0]); mesh=heatmap(axes[1],fitted)
colorbar(fig,mesh,fig.add_subplot(gs[1,1]),'Monotone detection frequency')
save(fig,'monotone_count_and_rank_emergence')

fig,ax=plt.subplots(figsize=(4.8,3.8)); count_panel(ax)
fig.subplots_adjust(left=.15,right=.98,bottom=.2,top=.98); save(fig,'monotone_spike_count')

fig=plt.figure(figsize=(9.5,4.35))
gs=fig.add_gridspec(2,2,height_ratios=[1,.045],width_ratios=[1.05,1],left=.075,right=.99,bottom=.19,top=.98,wspace=.4,hspace=.43)
axes=[fig.add_subplot(gs[0,j]) for j in range(2)]
mesh=heatmap(axes[0],raw); ratio_panel(axes[1])
colorbar(fig,mesh,fig.add_subplot(gs[1,0]),'Observed fraction above cutoff')
save(fig,'observed_rank_emergence_and_spectral_crossings')

fig,ax=plt.subplots(figsize=(4.9,3.9)); ratio_panel(ax)
fig.subplots_adjust(left=.16,right=.98,bottom=.2,top=.98); save(fig,'representative_rank_crossings')

facts={'all_numeric_checks_passed':True,'n_matrices':len(D),'n_depths':len(G),'full_depth_count':int(k[-1]),
    'focus_ranks':[int(focus[0]),int(focus[-1])],'selected_ranks':selected.tolist(),
    'maximum_absolute_mean_adjustment':float(abs(G.mean_adjustment).max()),
    'mean_adjustment_at_target_400':float(G.loc[G.target_umi.eq(400),'mean_adjustment'].iloc[0]),
    'minimum_grid_count_increment':float(np.diff(fine_k).min()),
    'maximum_probability_count_reconciliation_error':float(np.max(abs(fine_prob.sum(0)-fine_k))),
    'representative_crossings':C.loc[C['rank'].isin(selected)].to_dict('records'),
    'lowest_depth_summary':G.iloc[0].to_dict(),
    'raw_calls_preserved':True,'mp_edge_and_gap_cutoff_unchanged':True,
    'limitation':'Monotonicity is imposed on fitted detectability. Rank trajectories are re-ranked eigenvalues, not matched biological modes; emergence under a conservative cutoff does not establish a sharp BBP or biological phase transition.'}
def json_finite(value):
    if isinstance(value,dict): return {key:json_finite(item) for key,item in value.items()}
    if isinstance(value,list): return [json_finite(item) for item in value]
    if isinstance(value,float) and not np.isfinite(value): return None
    return value
facts=json_finite(facts)
(W/'validation.json').write_text(json.dumps(facts,indent=2,allow_nan=False)+'\n')
(W/'manifest.json').write_text(json.dumps({'inputs':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [SRC/'tables/spike_counts.csv',SRC/'tables/spike_membership.csv.gz']],
    'fit':'Weighted isotonic regression separately for each rank detection fraction; weights are 5 thinnings at lower depths and 1 original endpoint. Sum probabilities for expected count. Interpolate expected count with PCHIP in log UMI; distribute interval increments proportionally across ranks.',
    'rank_selection':'Final detected ranks whose fitted lowest-depth detection frequency is below 0.5.',
    'raw_sources_modified':False,'gap_threshold_refitted':False,'n_cells':5868,'n_frozen_hvgs':2000},indent=2)+'\n')
(W/'figure_caption.txt').write_text(
    'Conservative spike emergence in the T-cell data using the previously accepted smoothed spectral-gap cutoff. '
    'Left count panel: individual molecular thinnings and observed mean ± sample SD, with a monotone fitted expected count. The diamond is the one original 881-UMI matrix. '
    'Right heatmap: monotone fitted detection frequency for ranks 16–32. Each rank is fitted by weighted isotonic regression against log observed UMI, with the actual number of thinnings as weights. '
    'The expected count equals the sum of fitted rank detection frequencies. The count line uses monotone PCHIP interpolation; intermediate probabilities are interpolated consistently so their sum equals that line. '
    'A companion figure retains the unsmoothed observed detection heatmap and mean eigenvalue/cutoff ratios with sample SD across thinnings. '
    'The detection cutoff, MP edge, eigenvalues and raw spike calls are unchanged. The sweep contains 136 matrices at 28 levels, with five thinnings at lower depths and one unique original endpoint. '
    'The x-axis is the median UMI count within the frozen 2,000-HVG panel in 5,868 cells. '
    'Monotonicity is an imposed shape constraint, not independent evidence of a sharp transition. Rows follow eigenvalue ranks recalculated at each depth, not fixed biological components. '
    'Interpolated 20/50/80% depths are descriptive and should be interpreted at the resolution of the sampled depths. The endpoint supplies no replicate uncertainty.\n')
print(json.dumps(facts,indent=2),flush=True)
