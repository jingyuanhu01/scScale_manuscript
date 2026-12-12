#!/usr/bin/env python3
"""Export only values consumed by the final-figure renderer from completed analyses."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source-root',type=Path,required=True)
args=parser.parse_args()
R=args.source_root.resolve(); HERE=Path(__file__).resolve().parent.parent
A=R/'jingyuan/figure3_final_audit'; N=A/'01_information_scaling'; G=A/'02_mi_level_task_grid'; M=A/'03_metric_relationship'; V=R/'jingyuan/figure3_scvi'; P=R/'jingyuan/tcell_pathway_pilot'
FRACTIONS=(.15,.5,.8,1.);SEED=20260819
sources={}; exports={}
def read(p,**kw):
 p=Path(p);sources[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
 return pd.read_csv(p,**kw)
def save(stage,name,frame):
 dest=HERE/'data'/(stage[:2]+'_'+name);dest.parent.mkdir(parents=True,exist_ok=True)
 frame.to_csv(dest,index=False,compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
 exports[str(dest.relative_to(HERE))]={'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'rows':len(frame),'columns':list(frame.columns)}
s='02_scaling_law_fits'
for name in ['07_empirical_umi_summary.csv','07_umi_anchored_curve.csv','07_umi_anchored_parameters.csv']:save(s,name,read(N/'inputs/global_rna'/name))
for task in ['clustering','pseudotime','network']:
 for suffix in ['mi_points','curve','parameters']:
  name=f'05_{task}_{suffix}.csv';folder=N/('results/03_pseudotime_1d' if task=='pseudotime' else 'results/01_native_pipeline/05_representation_information_scaling');save(s,name,read(folder/name))
s='03_clustering_analysis'
coords=read(G/'results/01_clustering/01B_umap_coordinates.csv.gz',dtype={'cell_id':str})
cols=['cell_id','Cell_type','Time_point','level_index','target_information_fraction_of_full_depth','umap_1_aligned','umap_2_aligned']
save(s,'coordinates.csv.gz',coords[cols]);save(s,'ari.csv',read(M/'results/09_ari_main_panel/09_ari_depth_summary.csv'))
s='04_trajectory_analysis'
pt=read(G/'inputs/24_pseudotime/24_frozen_pseudotime_task_basis.csv.gz',dtype={'cell_id':str}).set_index('cell_id').Activation_pseudotime
cells=coords[coords.level_index==1].cell_id
p=pt.loc[cells].to_numpy();p=(p-p.min())/np.ptp(p)
save(s,'pseudotime.csv.gz',pd.DataFrame({'cell_id':cells,'pseudotime':p}))
save(s,'centres.csv',read(G/'results/04_trajectory/04E_slingshot_cluster_centres.csv'))
save(s,'edges.csv',read(G/'results/04_trajectory/04E_slingshot_mst_edges.csv'))
save(s,'spearman.csv',read(M/'results/10_spearman_main_panel/10_spearman_depth_summary.csv'))
s='05_network_analysis'
save(s,'nodes.csv',read(G/'results/05_coexpression_network/05F_network_nodes.csv'))
save(s,'edges.csv.gz',read(G/'results/05_coexpression_network/05F_network_edges.csv.gz'))
save(s,'jaccard.csv',read(M/'results/11_jaccard_main_panel/11_jaccard_summary.csv'))
s='06_deg_analysis'
t=read(P/'outputs/18_gene_detectability_heatmap/18_tcm16h_gene_detectability_heatmap_data.csv.gz')
save(s,'detection.csv.gz',t[['gene','target_global_mi','detection_probability','reference_logFC','reference_t','i50','direction','information_in_i_star','signed_detection_probability']])
s='07_pathway_analysis'
t=read(P/'outputs/10_pooled_mi_plot/10_pooled_pathway_discoverability_vs_global_mi.csv')
save(s,'detection.csv.gz',t[['pathway','fraction','global_mi_fitted','detection_probability']])
save(s,'parameters.csv',read(R/'jingyuan/tcell_information_scaling/outputs/06_scaling_fit/06_scaling_parameters.csv')[['parameter','estimate']])
s='08_additional_task_metrics'
for name in ['05_all_metric_pearson_cards.csv','05_all_metric_depth_series.csv.gz']:save(s,name,read(M/'results/05_all_metric_pearson'/name))
s='09_scvi_companion'
save(s,'snapshot_depths.csv',read(V/'manifests/snapshot_depths.csv'))
info=read(V/'01_information_scaling/information_points.csv.gz');info=info[(info.cohort=='native')&(info.design=='scaling')&(info.target=='scvi_reference')]
save(s,'information.csv.gz',info[['task','depth_index','view_id','U','I_empirical']])
save(s,'curves.csv',read(V/'01_information_scaling/fitted_curves.csv')[['task','U','I_fitted']])
sc=read(V/'02_mi_level_task_grid/umap_coordinates.csv.gz',dtype={'cell_id':str})
save(s,'coordinates.csv.gz',sc)
# Mean cluster centres are the Slingshot display vertices; no trajectory refit.
# Recreate the fixed-seed KMeans labels on the original aligned coordinates.
jobs=read(V/'manifests/jobs.csv');jobs=jobs[jobs.training_seed==0]
def folder(cohort,f):
 row=jobs[(jobs.cohort==cohort)&(jobs.view_id==f'snapshot_f{round(f*100):03d}')].iloc[0]
 return V/'outputs'/cohort/(str(row.view_id)+'_seed0')
def load_array(path):
 sources[str(path.relative_to(R))]=hashlib.sha256(path.read_bytes()).hexdigest();return np.load(path)
raw=[load_array(folder('native',f)/'umap.npy') for f in FRACTIONS]
target=raw[-1]-raw[-1].mean(0,keepdims=True);centres=[]
for j,(f,u) in enumerate(zip(FRACTIONS,raw)):
 a=u-u.mean(0,keepdims=True);rot,_=orthogonal_procrustes(a,target);u=a@rot;u*=max(float(np.sum(u*target)/np.sum(u**2)),0)
 stored=sc[sc.information_fraction==f]
 assert np.allclose(u,stored[['umap_1','umap_2']],atol=1e-5)
 labels=KMeans(n_clusters=12,n_init=20,random_state=SEED+500+j).fit_predict(u)
 pp=pt.loc[stored.cell_id].to_numpy();pp=(pp-pp.min())/np.ptp(pp)
 med=np.array([np.median(pp[labels==k]) for k in range(12)]);root=int(med.argmin())
 for k in range(12):
  c=u[labels==k].mean(0);centres.append(dict(information_fraction=f,cluster_id=k,umap_1=c[0],umap_2=c[1],is_root=k==root))
save(s,'centres.csv',pd.DataFrame(centres));save(s,'edges.csv',read(V/'02_mi_level_task_grid/slingshot_edges.csv'))
save(s,'heatmap.csv.gz',read(V/'02_mi_level_task_grid/heatmap_values.csv.gz'))
panel=read(V/'inputs/network/frozen_network_nodes.csv');save(s,'network_nodes.csv',panel[['gene','module','network_x','network_y']])
edges=[]
for f in FRACTIONS:
 c=load_array(folder('network',f)/'panel_correlation.npy');a,b=np.triu_indices(len(c),1);keep=abs(c[a,b])>=.20
 for i,j in zip(a[keep],b[keep]):edges.append(dict(information_fraction=f,source_gene=panel.iloc[i].gene,target_gene=panel.iloc[j].gene,correlation=c[i,j]))
save(s,'network_edges.csv.gz',pd.DataFrame(edges))
# Cache the exact density curves, not 156k per-cell probe scores.
projections=[read(folder('separation',f)/'separation_scores.csv.gz') for f in FRACTIONS]
scorelim=max(2.5,np.quantile(abs(np.concatenate([t.score.to_numpy() for t in projections])),.995)*1.04)
x=np.linspace(-scorelim,scorelim,300);density=[]
for f,table in zip(FRACTIONS,projections):
 for pair in ['TN vs TCM','TN vs TEM','TN vs TEMRA']:
  sub=table[table.pair==pair]
  for label in ['TN',pair.split(' vs ')[1]]:
   y=sub.loc[sub.Cell_type==label,'score'].to_numpy();y=y[np.isfinite(y)]
   if len(y)>20000:y=np.random.default_rng(SEED).choice(y,20000,replace=False)
   density.append(pd.DataFrame({'information_fraction':f,'pair':pair,'Cell_type':label,'x':x,'density':gaussian_kde(y)(x)}))
save(s,'densities.csv.gz',pd.concat(density,ignore_index=True))
# Saved scVI recovery: all three metrics use own full-depth model outputs.
# Run analysis stage 09 / 13_companion_network.py after the original evaluation.
recovery=read(V/'03_metric_relationship/companion_recovery.csv')
recovery=recovery[(recovery.cohort=='native')&(recovery.design=='scaling')&recovery.metric.isin(['adjusted_rand_index','pseudotime_spearman','top_edge_overlap_fraction'])]
assert len(recovery)==36
save('09_scvi_companion','recovery.csv',recovery)
# Frozen pretrained scGPT companion exports (computed separately; no training).
scgpt=R/'jingyuan/figure3_scgpt_pretrained/plot_data'
for name in ['snapshot_depths.csv','information.csv.gz','curves.csv','coordinates.csv.gz','centres.csv','edges.csv','network_nodes.csv','network_edges.csv.gz','recovery.csv']:
 save('10_scgpt_companion',name,read(scgpt/name))

# Accepted BBP revision: copy saved results without refitting.
bbp=R/'jingyuan/tcell_supplementary_figure_20261105/revision2/source_data'
for name in ['A_displayed_MP_density.csv', 'A_displayed_bulk_QQ.csv', 'A_displayed_spectrum.csv', 'A_hybrid_histogram.csv', 'A_original_MP_fit_diagnostics.csv', 'B_count_depth_summary.csv', 'B_cutoff_curves_all_rules.csv', 'B_monotone_count_curve.csv', 'B_raw_MP_estimates.csv', 'B_smooth_monotone_count_curve.csv', 'B_spike_calls_by_matrix.csv', 'C_monotone_detection_curves.csv.gz', 'D_information_by_matrix_all32.csv.gz', 'D_raw_information_and_noise_depth_summary.csv', 'D_raw_information_and_noise_smooth_curves.csv', 'D_transition_markers.csv', 'E_displayed_enrichment.csv', 'E_enrichment_all625_by_PC.csv.gz', 'E_pathway_display_order.csv']:
 frame=read(bbp/name);dest=HERE/'data'/('11_'+name)
 dest.write_bytes((bbp/name).read_bytes())
 exports[str(dest.relative_to(HERE))]={'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'rows':len(frame),'columns':list(frame.columns)}
(HERE/'PLOT_DATA.json').write_text(json.dumps({'sources':sources,'exports':exports,'source_root':str(R),'note':'Final display values only. No model training, information estimation, or scaling refit. scVI density curves and KMeans display centres extracted with original settings.'},indent=2)+'\n')
print('Exported',len(exports),'final plotting tables')
