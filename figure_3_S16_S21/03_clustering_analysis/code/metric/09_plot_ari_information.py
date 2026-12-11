"""ARI versus the accepted Figure 3 global RNA information calibration.
Uses fixed-K=5 cluster preservation on the 5,868-cell, 2,000-HVG pipeline.
X uses [I_global(U)-I_global(0)]/[I_global(441)-I_global(0)], as in panel B.
Lines join measured depth means, without fitting a performance scaling law.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law')
BASE=ROOT/'jingyuan/figure3_final_audit'
WORK=BASE/'03_metric_relationship'
OUT=WORK/'results/09_ari_main_panel';OUT.mkdir(exist_ok=True)
metrics=pd.read_csv(WORK/'results/02_clustering_metrics/02_clustering_metrics.csv')
curve=pd.read_csv(BASE/'01_information_scaling/inputs/global_rna/07_umi_anchored_curve.csv').sort_values('U')
i0=float(np.interp(0,curve.U,curve.I_fitted));i_star=float(np.interp(441,curve.U,curve.I_fitted));span=i_star-i0
assert not metrics.view_id.duplicated().any() and len(metrics)==34
assert metrics.adjusted_rand_index.between(-1,1).all()
metrics['information_fraction']=(np.interp(metrics.U,curve.U,curve.I_fitted)-i0)/span
summary=metrics.groupby('depth_index',as_index=False).agg(U=('U','median'),information_fraction=('information_fraction','mean'),ari_mean=('adjusted_rand_index','mean'),ari_sd=('adjusted_rand_index','std'),n=('view_id','size')).fillna({'ari_sd':0})
assert len(summary)==12 and summary.n.tolist()==[3]*11+[1]
assert np.isclose(summary.information_fraction.iloc[-1],1)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.8,'axes.labelsize':15,'xtick.labelsize':12.75,'ytick.labelsize':12.75})
fig,ax=plt.subplots(figsize=(3,3))
for fraction in [.15,.5,.8,1.]:
 ax.axvline(fraction,color='#2563EB' if fraction==1 else '#6B7280',lw=1.2,ls=(0,(1,1.6)),alpha=.45,zorder=0)
ax.plot(summary.information_fraction,summary.ari_mean,color='#111827',lw=3.30,zorder=2)
ax.errorbar(summary.information_fraction,summary.ari_mean,yerr=summary.ari_sd,fmt='o',ms=6.75,mfc='white',mec='#111827',mew=.84,ecolor='#6B7280',elinewidth=.72,capsize=1.2,zorder=3)
ax.set(xlabel='Global RNA\ninformation '+r'$(I/I^*)$',ylabel='ARI',xlim=(0,1.04),ylim=(0,1.04))
ax.set_xticks([.15,.5,.8,1.]);ax.set_xticklabels(['0.15','0.5','0.8','1'])
ax.set_yticks([0,.25,.5,.75,1]);ax.set_yticklabels(['0','0.25','0.5','0.75','1'])
ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3,pad=1.5)
fig.tight_layout(pad=.4)
for ext in ['png','pdf']:fig.savefig(OUT/f'09_ari_vs_global_information.{ext}',dpi=600,facecolor='white')
summary.to_csv(OUT/'09_ari_depth_summary.csv',index=False)
metrics.to_csv(OUT/'09_ari_replicates.csv',index=False)
(OUT/'09_manifest.json').write_text(json.dumps(dict(metric='ARI to independently derived fixed molecular-reference K=5 clusters',n_cells=5868,n_HVG=2000,x_calibration='Accepted global RNA curve, baseline-corrected fraction of fitted full-depth information',I_global_0=i0,I_global_full_depth=i_star,uncertainty='sample SD across 3 thinning replicates; full depth has one observation',curve='straight segments connecting measured depth means; no fitted performance law',guides=[.15,.5,.8,1],snapshot_matching_note='ARI is from supplementary native-information cohort, not recomputed on separate panel C visualization cohorts'),indent=2)+'\n')
print(summary.to_string(index=False))
