#!/usr/bin/env python3
"""Smooth the existing full-count information curves; preserve accepted phase fits."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.interpolate import make_smoothing_spline,PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import ScalarFormatter,MaxNLocator

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_smooth_information_selected_20261105';T=W/'tables';F=W/'figures'
SOURCE=ROOT/'jingyuan/tcell_pc16_32_information_20261105/tables/ordered_pc_information.csv.gz'
EM=ROOT/'jingyuan/tcell_gap_emergence_20261105'
SELECTED=[5,10,15,20,25,30];ALL=np.arange(1,33)
P=pd.read_csv(SOURCE)
P['prefix_excess']=P.information_prefix_raw-P.information_prefix_null
assert len(P)==136*32
for mid,g in P.groupby('matrix_id'):
    g=g.sort_values('rank');assert np.allclose(np.cumsum(g.information_excess),g.prefix_excess,atol=1e-10,rtol=1e-10)
S=P.groupby(['target_umi','rank']).agg(U=('U','mean'),n=('matrix_id','size'),increment=('information_excess','mean'),increment_sd=('information_excess','std'),increment_min=('information_excess','min'),increment_max=('information_excess','max'),cumulative=('prefix_excess','mean'),cumulative_sd=('prefix_excess','std'),cumulative_min=('prefix_excess','min'),cumulative_max=('prefix_excess','max'),rho_conditional=('rho_conditional','mean'),detected=('detected','mean')).reset_index()
phase=pd.read_csv(EM/'tables/rank_phase_summary.csv')
S=S.merge(phase[['rank','target_umi','raw_detection','monotone_detection']],on=['rank','target_umi'],validate='one_to_one')
assert np.allclose(S.detected,S.raw_detection,atol=1e-12,rtol=0)
S.to_csv(T/'depth_summary_all32.csv',index=False)
S.loc[S['rank'].isin(SELECTED)].to_csv(T/'depth_summary_selected.csv',index=False)
grid=S.groupby('target_umi').agg(U=('U','first'),n=('n','first')).sort_values('U')
targets=grid.index.to_numpy();u=grid.U.to_numpy();weights=grid.n.to_numpy(float)
logu=np.log(u);x=(logu-logu[0])/(logu[-1]-logu[0]);n=len(x)
Y=S.pivot(index='target_umi',columns='rank',values='increment').reindex(index=targets,columns=ALL).to_numpy()
fine_u=np.geomspace(u[0],u[-1],1200);fine_x=(np.log(fine_u)-logu[0])/(logu[-1]-logu[0])
assert Y.shape==(28,32) and np.isfinite(Y).all()

# Evaluate linear smoothing operators once per penalty, then exact held-depth-out
# residuals for every PC via the hat-matrix identity. Replicate counts are weights.
candidates=[];operators=[];losses=[];fitted_at_nodes=[]
for lam in np.logspace(-8,3,60):
    operator=make_smoothing_spline(x,np.eye(n),w=weights,lam=lam)(x)
    edf=float(np.trace(operator))
    if edf>8.0:continue
    prediction=operator@Y
    residual=(Y-prediction)/(1-np.diag(operator))[:,None]
    loss=(weights/weights.mean())[:,None]*residual**2
    candidates.append((float(lam),edf));operators.append(operator);losses.append(loss);fitted_at_nodes.append(prediction)
assert len(candidates)>20
losses=np.asarray(losses);mean_loss=losses.mean(axis=1);se_loss=losses.std(axis=1,ddof=1)/np.sqrt(n)
curves=[];chosen=[];cvrows=[];node_predictions=[]
for j,rank in enumerate(ALL):
    best=int(np.argmin(mean_loss[:,j]));threshold=mean_loss[best,j]+se_loss[best,j]
    selected=int(np.flatnonzero(mean_loss[:,j]<=threshold)[-1])
    lam,edf=candidates[selected];fit=make_smoothing_spline(x,Y[:,j],w=weights,lam=lam)
    curve=fit(fine_x);nodes=fit(x)
    assert np.allclose(nodes,fitted_at_nodes[selected][:,j],atol=1e-9,rtol=1e-9)
    # Confirm the fast CV identity with an explicit omitted interior depth.
    omit=10;take=np.arange(n)!=omit
    excluded=make_smoothing_spline(x[take],Y[take,j],w=weights[take],lam=lam)(x[omit])
    predicted_loo=Y[omit,j]-(Y[omit,j]-nodes[omit])/(1-operators[selected][omit,omit])
    assert abs(excluded-predicted_loo)<1e-7
    curves.append(curve);node_predictions.append(nodes)
    chosen.append(dict(rank=int(rank),lambda_selected=lam,effective_df=edf,cv_mean=float(mean_loss[selected,j]),cv_min=float(mean_loss[best,j]),one_se_limit=float(threshold),minimum_fitted_increment=float(curve.min()),maximum_fitted_increment=float(curve.max())))
    for k,(penalty,degrees) in enumerate(candidates):cvrows.append(dict(rank=int(rank),penalty=penalty,effective_df=degrees,cv_mean=float(mean_loss[k,j]),cv_se=float(se_loss[k,j]),chosen=k==selected))
smooth=np.column_stack(curves);cumulative=np.cumsum(smooth,axis=1)
nodes=np.column_stack(node_predictions);cumulative_nodes=np.cumsum(nodes,axis=1)
assert np.max(abs(np.diff(np.column_stack([np.zeros(len(fine_u)),cumulative]),axis=1)-smooth))<1e-12
pd.DataFrame(chosen).to_csv(T/'smoothing_selection.csv',index=False);pd.DataFrame(cvrows).to_csv(T/'smoothing_cv.csv',index=False)
curvedata=pd.DataFrame(dict(rank=np.repeat(ALL,len(fine_u)),U=np.tile(fine_u,len(ALL)),increment=smooth.T.ravel(),cumulative=cumulative.T.ravel()))
curvedata.to_csv(T/'smoothed_information_all32.csv.gz',index=False)
curvedata.loc[curvedata['rank'].isin(SELECTED)].to_csv(T/'smoothed_information_selected.csv',index=False)

phasefine=pd.read_csv(EM/'tables/monotone_detection_curves.csv.gz')
phasefine=phasefine.loc[phasefine['rank'].isin(SELECTED)].copy();phasefine.to_csv(T/'accepted_smooth_phase_selected.csv.gz',index=False)
phasegrid=phasefine.pivot(index='rank',columns='U',values='monotone_detection').reindex(index=SELECTED)
phase_u=phasegrid.columns.to_numpy(float);phase_values=phasegrid.to_numpy()
assert np.all(np.diff(phase_values,axis=1)>=-1e-12) and np.all((phase_values>=0)&(phase_values<=1))

COLORS={5:'#287d9b',10:'#657889',15:'#ad688c',20:'#ad853a',25:'#c57834',30:'#72824f'}
INK='#34434e';cmap=LinearSegmentedColormap.from_list('detectability',['#f5f7f8','#287d9b'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':8})

def save(fig,name):
    assert not fig.texts and all(not ax.get_title() and not ax.texts for ax in fig.axes)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def depthaxis(ax):
    ax.set_xscale('log');ax.set_xlim(43,925);ax.set_xticks([50,100,200,400,800]);ax.minorticks_off();ax.xaxis.set_major_formatter(ScalarFormatter());ax.set_xlabel('Median HVG UMIs/cell')

def phase_panel(ax):
    le=np.log(phase_u);edges=np.exp(np.r_[le[0]-(le[1]-le[0])/2,(le[:-1]+le[1:])/2,le[-1]+(le[-1]-le[-2])/2])
    mesh=ax.pcolormesh(edges,np.arange(7),phase_values,cmap=cmap,vmin=0,vmax=1,shading='flat',rasterized=True)
    depthaxis(ax);ax.set_ylim(6,0);ax.set_yticks(np.arange(6)+.5,SELECTED);ax.tick_params(axis='y',length=0);ax.set_ylabel('Eigenvalue rank at each depth')
    return mesh

def draw_info(ax,rank,metric,legend=False):
    z=S.loc[S['rank'].eq(rank)].sort_values('U');many=z.n.gt(1);fit=curvedata.loc[curvedata['rank'].eq(rank)];color=COLORS[rank]
    # Bands interpolate the observed mean±SD endpoints, not a fit-confidence interval.
    xx=np.log(z.loc[many,'U']);bf=np.geomspace(z.loc[many,'U'].min(),z.loc[many,'U'].max(),600)
    lower=PchipInterpolator(xx,(z[metric]-z[metric+'_sd'])[many])(np.log(bf))
    upper=PchipInterpolator(xx,(z[metric]+z[metric+'_sd'])[many])(np.log(bf))
    ax.fill_between(bf,lower,upper,color=color,alpha=.08,lw=0)
    ax.scatter(z.loc[many,'U'],z.loc[many,metric],s=10,c=color,alpha=.55,lw=0,zorder=3)
    ax.scatter(z.loc[~many,'U'],z.loc[~many,metric],s=24,c=color,marker='D',lw=0,zorder=4)
    ax.plot(fit.U,fit[metric],color=color,lw=1.8,label=f'1–{rank}' if metric=='cumulative' else str(rank),zorder=5)
    depthaxis(ax)

fig=plt.figure(figsize=(10.3,4.8));left=fig.add_axes([.07,.25,.37,.73]);right=fig.add_axes([.60,.25,.38,.73])
mesh=phase_panel(left)
cb=fig.colorbar(mesh,cax=fig.add_axes([.12,.10,.27,.025]),orientation='horizontal');cb.set_ticks([0,.5,1]);cb.set_label('Monotone detection frequency')
for rank in SELECTED:draw_info(right,rank,'cumulative')
right.set_ylabel('Cumulative information above null (nats)');right.set_ylim(0,14);right.set_yticks([0,4,8,12]);right.legend(frameon=False,title='PCs included',loc='upper left',ncol=2,handlelength=1.4,columnspacing=1.3)
save(fig,'phase_and_cumulative_information_selected')

# Individual PCs need their own vertical scales to show small contributions
# without hiding them under PC5. Every panel's numeric scale is explicit.
fig,axes=plt.subplots(2,3,figsize=(12.3,6.7),sharex=True)
for ax,rank in zip(axes.ravel(),SELECTED):
    draw_info(ax,rank,'increment');ax.set_ylabel(f'PC{rank} information\nabove null (nats)')
    z=S.loc[S['rank'].eq(rank)];fit=curvedata.loc[curvedata['rank'].eq(rank)]
    low=min(0,float((z.increment-z.increment_sd.fillna(0)).min()),float(fit.increment.min()))
    high=max(float((z.increment+z.increment_sd.fillna(0)).max()),float(fit.increment.max()))
    ax.set_ylim(low-.025*(high-low),high+.06*(high-low));ax.yaxis.set_major_locator(MaxNLocator(4));ax.axhline(0,color=INK,lw=.6,alpha=.4)
for ax in axes[0]:ax.set_xlabel('')
fig.subplots_adjust(left=.075,right=.99,bottom=.13,top=.99,wspace=.36,hspace=.26)
save(fig,'individual_pc_information_smooth_selected')

fig,ax=plt.subplots(figsize=(5.5,4.3));fig.subplots_adjust(left=.16,right=.98,bottom=.18,top=.98)
for rank in SELECTED:draw_info(ax,rank,'cumulative')
ax.set_ylabel('Cumulative information above null (nats)');ax.set_ylim(0,14);ax.set_yticks([0,4,8,12]);ax.legend(frameon=False,title='PCs included',loc='upper left',ncol=2,handlelength=1.4)
save(fig,'cumulative_information_smooth_selected')

points=[]
for rank in SELECTED:
    z=S.loc[S['rank'].eq(rank)].sort_values('U');fit=curvedata.loc[curvedata['rank'].eq(rank)]
    points.append(dict(rank=rank,observed_low_increment=float(z.iloc[0].increment),observed_full_increment=float(z.iloc[-1].increment),observed_low_cumulative=float(z.iloc[0].cumulative),observed_full_cumulative=float(z.iloc[-1].cumulative),smooth_full_increment=float(fit.iloc[-1].increment),smooth_full_cumulative=float(fit.iloc[-1].cumulative)))
pd.DataFrame(points).to_csv(T/'selected_endpoint_summary.csv',index=False)
selected_smooth=smooth[:,np.array(SELECTED)-1];selected_cumulative=cumulative[:,np.array(SELECTED)-1]
facts=dict(all_numeric_checks_passed=True,selected_ranks=SELECTED,n_matrices=136,n_depths=28,n_points_per_curve=1200,existing_information_recomputed=False,cumulative_definition='PC1..k',reference='Same full881-UMI rank8 unscaled RNA score basis',maximum_additivity_error=float(np.max(abs(np.diff(np.column_stack([np.zeros(len(fine_u)),cumulative]),axis=1)-smooth))),smoothing='Natural cubic smoothing splines in scaled logUMI; replicate-count weights; held-depth-out CV with largest penalty within1SE; EDF capped at8; fit all32 individual increments and sum for cumulative curves.',selected_cumulative_curves_nested=bool((np.diff(selected_cumulative,axis=1)>=-1e-10).all()),fitted_information_forced_monotone=False,minimum_selected_fitted_increment=float(selected_smooth.min()),phase_curves_reused_without_refitting=True,cv_identity_checked_against_explicit_omission=True,endpoint_sd_missing=True,individual_panel_y_scales_differ=True,selected_smoothing=[r for r in chosen if r['rank'] in SELECTED],endpoint_summary=points)
(W/'validation.json').write_text(json.dumps(facts,indent=2)+'\n')
sources=[SOURCE,EM/'tables/rank_phase_summary.csv',EM/'tables/monotone_detection_curves.csv.gz']
(W/'manifest.json').write_text(json.dumps(dict(sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],reference='The fixed rank8 score basis from unscaled log1pCP10K RNA of all original5868 cells,2000HVGs and median881UMI. Shared molecules with thinned queries.',information='Conditional Gaussian CCA increments given earlier standardized query PCs, minus mean100-row-permutation null. Cumulative curves now start atPC1.',smoothing=facts['smoothing'],null_caveat='Permutation correction does not remove shared-reference bias.',rank_caveat='Query PCs re-ranked at each depth, not matched full-depth biological identities.'),indent=2)+'\n')
(W/'figure_caption.txt').write_text('Full-depth-reference information for PC ranks5,10,15,20,25,30 in the accepted45–881-UMI T-cell sweep. Left: the existing monotone detection fit, rendered on its dense smooth grid without refitting. Right: cumulative information in PCs1..k for the six selected endpoints. Information is estimated against the fixed rank8 PCA score basis of unscaled log1pCP10K RNA from the original881-UMI matrix; queries use feature-standardized PCA on the same2000HVGs and5868 cells. Individual conditional Gaussian information increments account for all earlier PCs; cumulative curves sum them fromPC1 and subtract the matching mean100-permutation null. Smooth lines are natural cubic smoothing-spline fits against logUMI, weighted by the number of realizations. Penalties use held-depth-out cross-validation with the one-standard-error rule and an effective-df cap of8. Each individual increment is fitted separately; cumulative fitted curves sum those increments, preserving additivity. Points are observed means, bands interpolate observed mean±thinningSD, and diamonds are the single original endpoint without a replicateSD. The companion figure shows each of the six individual PC contributions with explicitly different y-scales. Information values are not forced monotone or set to zero below the spectral cutoff. The full-depth reference shares molecules with queries, so this is a descriptive recovery measure, not independent-molecule validation or a percentage of total RNA information. Rows and curves follow spectral ranks, not fixed biological modes.\n')
print(json.dumps(facts,indent=2),flush=True)
