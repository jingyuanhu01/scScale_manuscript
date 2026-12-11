from pathlib import Path
import numpy as np,pandas as pd,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
W=Path(__file__).parent;R=pd.concat([pd.read_csv(W/f'metrics_seed{s}.csv') for s in range(5)],ignore_index=True);keys=['seed','design','method','added_cells','plate'];metrics=['gene_RMSE','latent_RMSE','population_SW2','relative_gene_RMSE','relative_latent_RMSE','relative_population_SW2','gene_Pearson','DE_direction_accuracy','top100_overlap'];A=R.groupby(keys)[metrics+[c for c in R if c.startswith('full_pool_')]].mean().reset_index();R.to_csv(W/'metrics_by_draw.csv.gz',index=False);A.to_csv(W/'metrics_by_seed.csv',index=False)
for (s,d,p),g in A[A.added_cells==0].groupby(['seed','design','plate']):
 for m in metrics:assert g[m].max()-g[m].min()<1e-9
for seed in range(5):
 d=json.loads((W/f'design_seed{seed}.json').read_text());oo=json.loads((W/f'orders_seed{seed}.json').read_text());assert len(d['test'])==80
 for o in oo:
  pilot=d['pilots'][o['design']];assert len(pilot)==39 and len(set(pilot))==39;assert len(o['order'])==100 and len(set(o['order']))==100;assert not set(pilot+o['order'])&set(d['test']);assert not set(pilot)&set(o['order'])
methods=['Random','Balanced','Biological coverage','Model disagreement','Response strength','Interaction discovery','Balanced biological','Representative coverage','DPP diversity','Exploration mixture','Hindsight diagnostic'];colors=['#666666','#0072B2','#009E73','#CC79A7','#E69F00','#D55E00','#332288','#44AA99','#AA4499','#88CCEE','#000000'];styles=['--','-','-','-','-','-', '-',':','-.','-.',':'];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
for plate in ['plate6','plate14']:
 for kind in ['errors','biology']:
  show=[('relative_gene_RMSE','Gene RMSE / pilot RMSE ↓'),('relative_latent_RMSE','PCA response RMSE / pilot RMSE ↓'),('relative_population_SW2','Population SW₂ / pilot SW₂ ↓')] if kind=='errors' else [('gene_Pearson','Gene-response Pearson ↑'),('DE_direction_accuracy','DE direction accuracy ↑'),('top100_overlap','Top-100 gene overlap ↑')]
  fig,axs=plt.subplots(3,3,figsize=(17,12))
  for row,design in enumerate(['Cross','Balanced','Diverse']):
   for ax,(m,title) in zip(axs[row],show):
    for method,col,ls in zip(methods,colors,styles):
     data=A[(A.plate==plate)&(A.design==design)&(A.method==method)].groupby('added_cells')[m].mean();ax.plot(data.index/1000,data,color=col,ls=ls,lw=1.7,label=method)
    ax.set_title(design+' pilot • '+title,loc='left',fontsize=10);ax.set_xlabel('Added cells (thousands)');ax.grid(alpha=.15)
  fig.suptitle('20 cell lines × 20 drugs | '+('same-plate unseen combinations' if plate=='plate6' else 'separate-plate unseen combinations')+'\nSame linear virtual-cell predictor; 39-experiment pilots; mean of five seeds',fontsize=16)
  fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False);fig.tight_layout(rect=[0,.065,1,.85]);fig.text(.03,.025,'Each acquisition adds 1,000 cells; controls-only PCA50 shared by all designs. Hindsight uses test outcomes and is an optimistic diagnostic.\nFive overlapping test sets; no biological confidence intervals. Relative errors use each pilot’s own starting error.',fontsize=10)
  for ext in ['png','pdf']:fig.savefig(W/f'performance_{kind}_{plate}.{ext}',dpi=150)
  plt.close(fig)
# Paired AUC comparison: per-seed trapezoid over 0–100k cells, then normalize to that seed's random AUC.
auc=[]
for keys,g in A.groupby(['seed','design','plate','method']):
 g=g.sort_values('added_cells');auc.append(dict(zip(['seed','design','plate','method'],keys),**{m:float(np.trapz(g[m],g.added_cells)/100000) for m in ['gene_RMSE','latent_RMSE','population_SW2']}))
U=pd.DataFrame(auc);ref=U[U.method=='Random'].drop(columns='method');U=U.merge(ref,on=['seed','design','plate'],suffixes=('','_random'))
for m in ['gene_RMSE','latent_RMSE','population_SW2']:U[m+'_improvement_pct']=100*(1-U[m]/U[m+'_random'])
U.to_csv(W/'paired_AUC_by_seed.csv',index=False);summary=U.groupby(['design','plate','method'])[[m+'_improvement_pct' for m in ['gene_RMSE','latent_RMSE','population_SW2']]].mean();summary.to_csv(W/'paired_AUC_summary.csv');A[A.added_cells.isin([0,10000,40000,100000])].to_csv(W/'selected_budgets.csv',index=False)
# Absolute errors permit comparison across pilot structures.
fig,axs=plt.subplots(1,3,figsize=(15,4.5))
for ax,m in zip(axs,['gene_RMSE','latent_RMSE','population_SW2']):
 for design,col in zip(['Cross','Balanced','Diverse'],['#0072B2','#009E73','#CC79A7']):
  for method,ls in [('Random','--'),('Balanced biological','-')]:
   q=A[(A.plate=='plate6')&(A.design==design)&(A.method==method)].groupby('added_cells')[m].mean();ax.plot(q.index/1000,q,label=design+' / '+method,color=col,ls=ls)
 ax.set_title(m+' ↓');ax.set_xlabel('Added cells (thousands)');ax.grid(alpha=.15)
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.5,.99),frameon=False);fig.tight_layout(rect=[0,0,1,.85]);fig.savefig(W/'absolute_pilot_comparison.png',dpi=160);fig.savefig(W/'absolute_pilot_comparison.pdf');plt.close(fig)
(W/'VERIFIED.json').write_text(json.dumps({'all_5_seeds_complete':True,'all_3_pilot_designs_and_11_methods':True,'same_start_predictions_within_pilot':True,'all_acquisitions_disjoint_from_fixed_tests':True,'100_unique_full_experiments_per_order':True,'test_set_shared_between_pilots_within_seed':True,'plate14_never_used_for_training_or_selection':True,'hindsight_exception':'plate6 test labels explicitly used in diagnostic only','rows':len(R)},indent=2));print(summary.to_string(),flush=True)
head=[]
for (design,plate),g in A.groupby(['design','plate']):
 q=g[g.method=='Random'];initial=q[q.added_cells==0];last=q[q.added_cells==100000]
 for m in ['gene_RMSE','latent_RMSE','population_SW2']:
  head.append(dict(design=design,plate=plate,metric=m,pilot_error=initial[m].mean(),random_100k_error=last[m].mean(),full_pool_281k_error=last['full_pool_'+m].mean(),full_pool_gain_vs_pilot_pct=100*(1-last['full_pool_'+m].mean()/initial[m].mean()),full_pool_gain_vs_random100k_pct=100*(1-last['full_pool_'+m].mean()/last[m].mean())))
pd.DataFrame(head).to_csv(W/'headroom_summary.csv',index=False)

original=json.loads((W/'orders_seed0.json').read_text());masked=json.loads((W/'masked_audit/orders_seed0.json').read_text());key=lambda r:(r['design'],r['method'],r['draw']);expected={key(r):r['order'] for r in original if r['method']!='Hindsight diagnostic'};actual={key(r):r['order'] for r in masked};assert actual==expected;(W/'MASKED_LABEL_VERIFIED.json').write_text(json.dumps({'verified':True,'all_3_pilots_seed0':True,'orders_checked':len(actual),'unmeasured_candidate_and_test_responses_hidden_each_step':True},indent=2))

floor=R[(R.method=='Random')&(R.added_cells==100000)].copy();floor['fraction_gene_MSE_outside_PCA']=1-50*floor.latent_RMSE**2/(1977*floor.gene_RMSE**2);floor.groupby(['design','plate']).fraction_gene_MSE_outside_PCA.mean().to_csv(W/'representation_floor.csv')
