#!/usr/bin/env python3
"""All32-rank emergence and sign-invariant pathway heatmaps."""
from pathlib import Path
import json, hashlib, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, Patch
from matplotlib.ticker import ScalarFormatter
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
W=ROOT/'jingyuan/tcell_all32_heatmaps_20261105';T=W/'tables';F=W/'figures'
OLD=ROOT/'jingyuan/tcell_spikes_16_32_biology_20261105'
EM=ROOT/'jingyuan/tcell_gap_emergence_20261105'
GAP=ROOT/'jingyuan/tcell_gap_cutoff_20261105'
RANKS=np.arange(1,33); BLUE='#287d9b';INK='#34434e';GRAY='#aebbc4';CAP=6.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','legend.fontsize':8})
qmap=LinearSegmentedColormap.from_list('enrichment_q',['#ffffff','#d9e8ed','#88b5c4',BLUE,'#15536c'])
dmap=LinearSegmentedColormap.from_list('gap_detection',['#f5f7f8',BLUE])

def save(fig,name):
    assert not fig.texts and all(not a.get_title() and not a.texts for a in fig.axes)
    for ext in ['png','pdf','svg']:fig.savefig(F/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

# Exactly reuse accepted sampled monotone detection values and count curve.
phase=pd.read_csv(EM/'tables/rank_phase_summary.csv')
summary=pd.read_csv(EM/'tables/count_depth_summary.csv').sort_values('U')
curve=pd.read_csv(EM/'tables/monotone_count_curve.csv')
calls=pd.read_csv(GAP/'tables/spike_counts.csv')
targets=summary.target_umi.to_numpy();u=summary.U.to_numpy();lx=np.log(u)
prob=phase.pivot(index='rank',columns='target_umi',values='monotone_detection').reindex(index=RANKS,columns=targets).to_numpy()
assert prob.shape==(32,28) and np.isfinite(prob).all()
assert np.all(np.diff(prob,axis=1)>=-1e-12) and np.all(np.diff(prob,axis=0)<=1e-12)
assert np.allclose(prob.sum(0),summary.monotone_mean,atol=1e-10)
assert np.allclose(prob[:,-1],1)
phase.to_csv(T/'phase_transition_pc1_32_values.csv',index=False)
xedge=np.exp(np.r_[lx[0]-(lx[1]-lx[0])/2,(lx[:-1]+lx[1:])/2,lx[-1]+(lx[-1]-lx[-2])/2])

def depthaxis(ax):
    ax.set_xscale('log');ax.set_xlim(43,925);ax.set_xticks([50,100,200,400,800]);ax.minorticks_off()
    ax.xaxis.set_major_formatter(ScalarFormatter());ax.set_xlabel('Median HVG UMIs/cell')

def phase_panel(ax):
    mesh=ax.pcolormesh(xedge,np.arange(.5,33.5),prob,cmap=dmap,vmin=0,vmax=1,shading='flat',rasterized=True)
    depthaxis(ax);ax.set_ylim(32.5,.5);ax.set_yticks(RANKS);ax.tick_params(axis='y',length=0,labelsize=8.5)
    ax.set_ylabel('Eigenvalue rank at each depth')
    return mesh

fig=plt.figure(figsize=(6.2,6.6));ax=fig.add_axes([.12,.23,.84,.75]);mesh=phase_panel(ax)
cb=fig.colorbar(mesh,cax=fig.add_axes([.22,.09,.64,.025]),orientation='horizontal');cb.set_ticks([0,.5,1]);cb.set_label('Monotone detection frequency')
save(fig,'phase_transition_pc1_32')

fig=plt.figure(figsize=(10.4,6.6));left=fig.add_axes([.07,.23,.37,.75]);right=fig.add_axes([.57,.23,.40,.75])
rep=calls.loc[calls.matrix_id.ne('original_full')]
left.scatter(rep.U,rep.n_gap,s=12,c=GRAY,alpha=.7,lw=0,label='Individual thinnings',zorder=2)
take=summary.n.gt(1)
left.errorbar(summary.loc[take,'U'],summary.loc[take,'raw_mean'],yerr=summary.loc[take,'raw_sd'],fmt='none',ecolor=GRAY,elinewidth=1,capsize=2,label='Observed mean ± SD',zorder=1)
left.plot(curve.U,curve.monotone_mean,c=BLUE,lw=2,label='Monotone fit',zorder=3)
left.scatter([u[-1]],[32],s=28,marker='D',c=BLUE,lw=0,zorder=4)
depthaxis(left);left.set_ylabel('Number of conservative spikes');left.set_ylim(0,36);left.set_yticks([0,10,20,30]);left.legend(frameon=False,loc='upper left')
mesh=phase_panel(right);cb=fig.colorbar(mesh,cax=fig.add_axes([.61,.09,.32,.025]),orientation='horizontal');cb.set_ticks([0,.5,1]);cb.set_label('Monotone detection frequency')
save(fig,'monotone_count_and_pc1_32_emergence')

d=pd.read_csv(T/'pathway_enrichment_merged_all625.csv.gz')
chosen=pd.read_csv(OLD/'tables/heatmap_overview_pathway_selection.csv')
assert len(chosen)==20 and not d.duplicated(['pathway_key','rank']).any()
chosen.to_csv(T/'heatmap_overview_pathway_selection.csv',index=False)
records=[]

def pathway_fig(rows,name,full=False):
    n=len(rows)
    max_lines=max(label.count('\n')+1 for label in rows.display_label)
    height=n*(.45 if max_lines>2 else .32)/.825+1.5 if full else 6.8
    fig=plt.figure(figsize=(13.7,height));bottom=.15 if full else .17
    ax=fig.add_axes([.31,bottom,.61,.975-bottom]);keys=rows.pathway_key.tolist()
    q=d.pivot(index='pathway_key',columns='rank',values='q_detection_matched_either_global').reindex(index=keys,columns=RANKS).to_numpy()
    keep=d.pivot(index='pathway_key',columns='rank',values='supported_either').reindex(index=keys,columns=RANKS).to_numpy(bool)
    score=-np.log10(np.clip(q,1e-300,1));assert q.shape==(n,32) and np.isfinite(score).all()
    mesh=ax.pcolormesh(np.arange(33),np.arange(n+1),score,cmap=qmap,vmin=0,vmax=CAP,shading='flat',rasterized=True,edgecolors='#e8edf0',linewidth=.3)
    for row,col in np.argwhere(keep):ax.add_patch(Rectangle((col+.06,row+.06),.88,.88,fill=False,edgecolor=INK,lw=.65))
    ax.set_ylim(n,0);ax.set_xlim(0,32);ax.set_xticks(np.arange(32)+.5,RANKS);ax.set_yticks(np.arange(n)+.5,rows.display_label,fontsize=8.5 if full else 9)
    ax.tick_params(axis='both',length=0);ax.set_xlabel('PC')
    for spine in ax.spines.values():spine.set_visible(False)
    cax=fig.add_axes([.945,bottom,.012,min(.55,.975-bottom)])
    cb=fig.colorbar(mesh,cax=cax,extend='max');cb.set_ticks([0,1.30103,2,4,6]);cb.set_ticklabels(['0','1.3','2','4','6']);cb.set_label('−log₁₀ adjusted enrichment P (q)')
    fig.legend(handles=[Patch(facecolor='white',edgecolor=INK,label='Outlined: q ≤ 0.05 under both tests')],frameon=False,loc='lower center',bbox_to_anchor=(.60,.02),fontsize=9)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    boxes=[label.get_window_extent(renderer) for label in ax.get_yticklabels()]
    assert all(boxes[i].y0>=boxes[i+1].y1 for i in range(len(boxes)-1)), 'Overlapping pathway labels'
    for ri,key in enumerate(keys):
        for ci,rank in enumerate(RANKS):records.append(dict(figure=name,pathway_key=key,rank=int(rank),q=float(q[ri,ci]),minus_log10_q=float(score[ri,ci]),color_value=float(min(CAP,score[ri,ci])),outlined=bool(keep[ri,ci])))
    return fig

save(pathway_fig(chosen,'pathway_by_pc1_32_merged'),'pathway_by_pc1_32_merged')
overview=d.loc[d.pathway_key.isin(chosen.pathway_key)].merge(chosen[['pathway_key','display_label']],on='pathway_key',validate='many_to_one')
overview.to_csv(T/'heatmap_overview_values.csv',index=False)
hits=d.loc[d.supported_either].sort_values(['q_supported_either_global','rank'])
full=hits.drop_duplicates('pathway_key')[['pathway_key','collection','pathway_id','pathway','rank','q_supported_either_global']].rename(columns={'rank':'peak_pc','q_supported_either_global':'best_q'}).sort_values(['peak_pc','best_q','collection','pathway']).reset_index(drop=True)
full['display_label']=[textwrap.fill(name+(' (Hallmark)' if collection=='Hallmark' else ''),49) for name,collection in zip(full.pathway,full.collection)]
full.to_csv(T/'heatmap_all_supported_pathway_order.csv',index=False)
(F/'supplement_pages').mkdir(exist_ok=True)
with PdfPages(F/'all_supported_pathways_by_pc1_32.pdf') as pdf:
    for page,start in enumerate(range(0,len(full),28),1):
        name=f'all_supported_pathways_page{page:02d}';fig=pathway_fig(full.iloc[start:start+28],name,True)
        pdf.savefig(fig,bbox_inches='tight',pad_inches=.08)
        fig.savefig(F/'supplement_pages'/f'{name}.png',dpi=160,bbox_inches='tight',pad_inches=.08);plt.close(fig)
render=pd.DataFrame(records);render.to_csv(T/'heatmap_rendered_values.csv.gz',index=False)
check=render.merge(d[['pathway_key','rank','q_detection_matched_either_global','supported_either']],on=['pathway_key','rank'],validate='many_to_one')
assert np.allclose(check.q,check.q_detection_matched_either_global,rtol=0,atol=0)
assert np.array_equal(check.outlined,check.supported_either)
facts=dict(all_numeric_checks_passed=True,n_phase_ranks=32,n_phase_depths=28,phase_probabilities_unchanged=True,phase_monotone=True,phase_rank_probabilities_sum_to_accepted_count=True,mp_and_gap_cutoffs_unchanged=True,n_pathway_pcs=32,n_overview_pathways=20,n_all_supported_pathways=len(full),n_supplement_pages=int(np.ceil(len(full)/28)),all_displayed_values_reconciled=True,color_cap=6,overview_supported_cells=int(overview.supported_either.sum()),n_merged_tests=20000)
(W/'plot_validation.json').write_text(json.dumps(facts,indent=2)+'\n')
(W/'figure_captions.txt').write_text(
    'Phase-transition heatmap: all32 eigenvalue ranks, using the accepted monotone fitted detection frequencies under the unchanged smoothed conservative spectral-gap cutoff. Five thinnings at each lower sampled depth and one original881-UMI endpoint; 136 matrices at28 depth levels. Each column uses observed median HVG UMIs/cell on a log axis; UMI bins follow the prior accepted display. The full 32-rank probabilities sum to the accepted expected spike count. Rows follow re-ranked eigenvalues at each depth, not matched biological identities. Monotonicity is imposed and does not establish a sharp BBP transition.\n\n'
    'Pathway heatmap: same20 representative pathway rows, expanded to original881-UMI PCs1–32. Positive and negative top50 loading tails are combined by the Bonferroni minimum P: min(1,2*min(p_positive,p_negative)), then BH corrected over all625 pathways x32 PCs =20000 pairs. Color shows -log10 of the merged detection-stratified q, capped at6; every q is displayed including nonsignificant values. Outlines use a conservative dual-null test: within each tail take the maximum of ordinary and detection-stratified raw P (or1 when overlap<3), combine the two tails by the same Bonferroni min-P, apply global BH, and retain q<=0.05. This requires evidence under both backgrounds in the same tail and is invariant to PC sign. Exact direction-specific and merged values are retained. The supplemental PDF includes every pathway with at least one outlined cell. Enrichment is not pathway activity or the proportion of PC information. Rare-gene and cell-concentration limitations from the biological analysis still apply.\n')
print(json.dumps(facts,indent=2),flush=True)
