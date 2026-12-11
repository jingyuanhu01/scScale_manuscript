"""Signed-edge Jaccard preservation of the exact 100-gene visualization network.
Reference = full-depth visualization network; |standardized covariance| >= .20.
Opposite signs count as distinct edges. No embedding coordinates enter metric.
"""
from pathlib import Path
import importlib.util,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');BASE=ROOT/'jingyuan/figure3_final_audit'
GRID=BASE/'02_mi_level_task_grid';WORK=BASE/'03_metric_relationship';OUT=WORK/'results/11_jaccard_main_panel';OUT.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('original',GRID/'code/05_plot_preliminary_network_levels.py');original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
nodes=pd.read_csv(GRID/'results/05_coexpression_network/05F_network_nodes.csv')
counts,cells,genes=original.load_selected_counts();lookup={g:i for i,g in enumerate(genes.astype(str))};indices=np.array([lookup[g] for g in nodes.gene])
curve=pd.read_csv(BASE/'01_information_scaling/inputs/global_rna/07_umi_anchored_curve.csv').sort_values('U')
i0=float(np.interp(0,curve.U,curve.I_fitted));i_star=float(np.interp(441,curve.U,curve.I_fitted))
manifest=pd.read_csv(BASE/'01_information_scaling/results/01_native_pipeline/01_log_umi_views/01_view_manifest.csv')

def edge_set(C):
 a,b=np.where(np.triu(abs(C)>=.20,1))
 return {(int(i),int(j),int(np.sign(C[i,j]))) for i,j in zip(a,b)}
reference_C=original.standardized_correlation(counts,indices);reference=edge_set(reference_C)
cache=GRID/'results/07_full_covariance_spectral_network'
saved=np.load(cache/'12_covariance_f100.npz',allow_pickle=False)
assert np.allclose(np.triu(reference_C,1),np.triu(saved['covariance'],1),atol=1e-8)
assert len(reference)==1298

def measure(C):
 e=edge_set(C);intersection=len(e & reference);union=len(e | reference)
 return dict(jaccard=intersection/union if union else 1.,n_edges=len(e),intersection=intersection,union=union)

rows=[]
for r in manifest.itertuples(index=False):
 sampled=original.thin_counts(counts,float(r.sampling_rate),int(r.seed))
 C=original.standardized_correlation(sampled,indices)
 # The x coordinate is the shared sampling-rate calibration used by panel C.
 U=441*float(r.sampling_rate);fraction=(float(np.interp(U,curve.U,curve.I_fitted))-i0)/(i_star-i0)
 rows.append(dict(view_id=r.view_id,depth_index=int(r.depth_index),sampling_rate=float(r.sampling_rate),seed=int(r.seed),information_fraction=fraction,**measure(C)))
 print(r.view_id,rows[-1]['jaccard'],flush=True)
raw=pd.DataFrame(rows);summary=raw.groupby('depth_index',as_index=False).agg(information_fraction=('information_fraction','mean'),jaccard_mean=('jaccard','mean'),jaccard_sd=('jaccard','std'),n=('view_id','size')).fillna({'jaccard_sd':0})
checkpoints=[]
for f in [.15,.5,.8,1.]:
 b=np.load(cache/f'12_covariance_f{round(f*100):03d}.npz',allow_pickle=False)
 assert np.array_equal(b['gene'],nodes.gene.to_numpy())
 checkpoints.append(dict(information_fraction=f,**measure(b['covariance'])))
assert np.isclose(summary.jaccard_mean.iloc[-1],1)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.8,'axes.labelsize':15,'xtick.labelsize':12.75,'ytick.labelsize':12.75})
fig,ax=plt.subplots(figsize=(3,3))
for f in [.15,.5,.8,1.]:ax.axvline(f,color='#2563EB' if f==1 else '#6B7280',lw=1.2,ls=(0,(1,1.6)),alpha=.45,zorder=0)
ax.plot(summary.information_fraction,summary.jaccard_mean,color='#111827',lw=3.30,zorder=2)
ax.errorbar(summary.information_fraction,summary.jaccard_mean,yerr=summary.jaccard_sd,fmt='o',ms=6.75,mfc='white',mec='#111827',mew=.84,ecolor='#6B7280',elinewidth=.72,capsize=1.2,zorder=3)
ax.set(xlabel='Global RNA\ninformation '+r'$(I/I^*)$',ylabel='Jaccard overlap',xlim=(0,1.04),ylim=(0,1.04))
ax.set_xticks([.15,.5,.8,1]);ax.set_xticklabels(['0.15','0.5','0.8','1'])
ax.set_yticks([0,.25,.5,.75,1]);ax.set_yticklabels(['0','0.25','0.5','0.75','1'])
ax.spines[['top','right']].set_visible(False);ax.tick_params(length=3,pad=1.5);fig.tight_layout(pad=.4)
for ext in ['png','pdf']:fig.savefig(OUT/f'11_network_jaccard_vs_information.{ext}',dpi=600,facecolor='white')
raw.to_csv(OUT/'11_jaccard_replicates.csv',index=False);summary.to_csv(OUT/'11_jaccard_summary.csv',index=False);pd.DataFrame(checkpoints).to_csv(OUT/'11_snapshot_jaccard.csv',index=False)
(OUT/'11_manifest.json').write_text(json.dumps(dict(metric='signed-edge Jaccard: intersection / union',threshold=.20,n_genes=100,n_cells=len(cells),reference='same full-depth 16 h 100-gene visualization network; self-comparison at full depth equals 1 by construction',reference_edges=len(reference),uncertainty='mean +/- sample SD across three thinning replicates, single full-depth anchor',x_axis='shared global information calibration evaluated at 441 * sampling rate, baseline corrected',snapshot_values='computed from exact saved covariance graphs, retained in CSV but not drawn',summary=checkpoints),indent=2)+'\n')
print(summary.to_string(index=False));print(checkpoints)
