"""Compare query representations to both scVI and original molecular references."""
import json
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr,kendalltau,pearsonr
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,average_precision_score
from common import *

def main():
    jobs=pd.read_csv(WORK/'manifests/jobs.csv');missing=[int(r.job_index) for _,r in jobs.iterrows() if not (output_path(r)/'FEATURES_SUCCESS').exists()]
    if missing:raise RuntimeError(f'Incomplete model/features: {missing}')
    out=WORK/'03_metric_relationship';out.mkdir(exist_ok=True)
    original_cluster=pd.read_csv(NATIVE/'02_clustering_representations/02_cluster_assignments.csv.gz')
    original_cluster=original_cluster[original_cluster.view_id=='molecular_reference'].cluster.to_numpy()
    original_pt=pd.read_csv(NATIVE/'03_pseudotime_representations/03_pseudotime_values.csv.gz')
    original_pt=original_pt[original_pt.view_id=='molecular_reference'].pseudotime.to_numpy()
    # The same count-derived reference graph used by the original Figure 3.
    graphmod=original('01_information_scaling','04_generate_network_representations.py','graph_reference')
    meta=pd.read_csv(WORK/'inputs/native/metadata.csv.gz')
    x=sparse.load_npz(WORK/'inputs/native/molecular_reference.npz');adj=graphmod.donor_standardize(norm(x),meta.Donor.astype(str).to_numpy())
    g=(adj.T@adj).astype('float64')/(len(meta)-meta.Donor.nunique());original_edges=g[np.triu_indices(g.shape[0],1)]
    original_bases={}
    for name,folder in [('clustering','02_clustering_representations'),('pseudotime','03_pseudotime_representations'),('network','04_network_representations')]:
        original_bases[name]=pd.read_csv(NATIVE/f'{folder}/representations/molecular_reference.csv.gz').iloc[:,1:].to_numpy().T
    global_points=pd.read_csv(BASE/'03_metric_relationship/results/01_global_rna_information/01_global_rna_information_points.csv').set_index('view_id')
    measures=[];mirows=[];audits=[]
    def metric(row,name,value,task,target='original_reference'):
        measures.append({**row.to_dict(),'task':task,'metric':name,'target':target,'value':float(value)})
    for _,row in jobs.iterrows():
        folder=output_path(row);audit=json.loads((folder/'training_audit.json').read_text());audits.append({**row.to_dict(),'epochs':audit['epochs'],'seconds':audit['elapsed_seconds'],'elbo_best':audit['validation_elbo_best'],'elbo_last':audit['validation_elbo_last'],'hit_epoch_cap':audit['epochs']>=400})
        if row.design=='reference':continue
        refrow=jobs[(jobs.cohort==row.cohort)&(jobs.training_seed==row.training_seed)&(jobs.design=='reference')]
        if row.cohort=='native':
            f=np.load(folder/'features.npz');ref=np.load(output_path(refrow.iloc[0])/'features.npz')
            for task,key in [('latent','latent'),('clustering','clustering'),('pseudotime','pseudotime_basis'),('network','network')]:
                targets=[('scvi_reference',ref[key])]
                if task in original_bases:targets.append(('original_reference',original_bases[task]))
                for target,b in targets:
                    mirows.append({**row.to_dict(),'task':task,'target':target,'rank':f[key].shape[1],'n_entities':len(b),**information(f[key],b)})
            for target,cl,pt,edges in [('original_reference',original_cluster,original_pt,original_edges),('scvi_reference',ref['clusters'],ref['pseudotime'],ref['edges'])]:
                metric(row,'adjusted_rand_index',adjusted_rand_score(cl,f['clusters']),'Clustering',target)
                metric(row,'normalized_mutual_information',normalized_mutual_info_score(cl,f['clusters']),'Clustering',target)
                metric(row,'pseudotime_spearman',spearmanr(pt,f['pseudotime']).statistic,'Pseudotime',target)
                metric(row,'pseudotime_concordance_index',(kendalltau(pt,f['pseudotime']).statistic+1)/2,'Pseudotime',target)
                metric(row,'pseudotime_normalized_rmse',np.sqrt(np.mean((pt-f['pseudotime'])**2))/np.std(pt,ddof=1),'Pseudotime',target)
                top=np.argpartition(abs(edges),-10000)[-10000:];qt=np.argpartition(abs(f['edges']),-10000)[-10000:]
                metric(row,'all_edge_spearman',spearmanr(edges,f['edges']).statistic,'Coexpression network',target)
                metric(row,'reference_top_edge_spearman',spearmanr(edges[top],f['edges'][top]).statistic,'Coexpression network',target)
                metric(row,'top_edge_overlap_fraction',len(set(top)&set(qt))/10000,'Coexpression network',target)
            for name,value in json.loads((folder/'label_metrics.json').read_text()).items():metric(row,name,value,'Clustering','biological_labels')
        elif row.cohort=='separation':
            table=pd.read_csv(folder/'separation_metrics.csv')
            for _,p in table.iterrows():
                for name in ('roc_auc','average_precision','balanced_accuracy','score_separation'):metric(row,p['pair']+': '+name,p[name],'Cell-type separation','donor_heldout_labels')
        elif row.cohort=='deg':
            table=pd.read_csv(folder/'differential_expression.csv.gz');ref=pd.read_csv(output_path(refrow.iloc[0])/'differential_expression.csv.gz')
            current=np.load(folder/'balanced_expression.npz');reference=np.load(output_path(refrow.iloc[0])/'balanced_expression.npz')['expression']
            values=current['expression'];gene_names=current['gene'];markers=pd.read_csv(WORK/'inputs/deg/fixed_markers.csv');idx=pd.Index(gene_names).get_indexer(markers.gene)
            # Frozen gene-level expression target from actual reference molecules, not decoded estimates.
            from importlib import import_module
            balanced=import_module('03_features').balanced
            cache=WORK/'inputs/deg/original_reference_balanced.npy'
            if not cache.exists():
                counts=sparse.load_npz(WORK/'inputs/deg/molecular_reference.npz');tot=np.asarray(counts.sum(1)).ravel();expr=counts.toarray()/np.maximum(tot[:,None],1)
                np.save(cache,balanced(expr,pd.read_csv(WORK/'inputs/deg/metadata.csv.gz'),tot))
            raw_reference=np.load(cache)
            if int(row.training_seed)==0:
                counts=sparse.load_npz(view_path(row));tot=np.asarray(counts.sum(1)).ravel()
                raw_marker=balanced(counts[:,idx].toarray()/np.maximum(tot[:,None],1),pd.read_csv(WORK/'inputs/deg/metadata.csv.gz'),tot)
                raw_effect=raw_marker-raw_marker.mean(1,keepdims=True);ref_effect=raw_reference[idx]-raw_reference[idx].mean(1,keepdims=True)
                metric(row,'marker_effect_pearson',pearsonr(raw_effect.ravel(),ref_effect.ravel()).statistic,'DEG','original_workflow_baseline')
                metric(row,'marker_effect_spearman',spearmanr(raw_effect.ravel(),ref_effect.ravel()).statistic,'DEG','original_workflow_baseline')
            for target,r in [('original_reference',raw_reference),('scvi_reference',reference)]:
                ve=values-values.mean(1,keepdims=True);re=r-r.mean(1,keepdims=True)
                metric(row,'marker_effect_pearson',pearsonr(ve[idx].ravel(),re[idx].ravel()).statistic,'DEG',target)
                metric(row,'marker_effect_spearman',spearmanr(ve[idx].ravel(),re[idx].ravel()).statistic,'DEG',target)
                metric(row,'marker_direction_agreement',np.mean(np.sign(ve[idx])==np.sign(re[idx])),'DEG',target)
                mirows.append({**row.to_dict(),'task':'marker','target':target,'rank':4,'n_entities':len(idx),**information(basis(ve[idx],4),basis(re[idx],4))})
            for label in TYPES:
                t=table[table.Cell_type==label].set_index('gene');r=ref[ref.Cell_type==label].set_index('gene').loc[t.index]
                detected=t['is_de_fdr_0.05'].astype(str).str.lower().eq('true').to_numpy();positive=r['is_de_fdr_0.05'].astype(str).str.lower().eq('true').to_numpy()
                agree=np.sign(t.lfc_mean.to_numpy())==np.sign(r.lfc_mean.to_numpy())
                metric(row,label+': scVI_nDEG',detected.sum(),'DEG','scvi_reference')
                metric(row,label+': DEG_recall',np.sum(detected&positive&agree)/max(positive.sum(),1),'DEG','scvi_reference')
                metric(row,label+': DEG_precision',np.sum(detected&positive&agree)/max(detected.sum(),1),'DEG','scvi_reference')
                marker_truth=np.isin(t.index,markers.loc[markers.Cell_type==label,'gene'])
                metric(row,label+': reference_marker_AP',average_precision_score(marker_truth,t.lfc_mean.to_numpy()),'DEG','frozen_marker_panel')
        else:
            # Snapshot target is original full-count network; this is not an independent holdout.
            panel=pd.read_csv(WORK/'inputs/network/frozen_network_nodes.csv');cache=WORK/'inputs/network/reference_correlation.npy'
            if not cache.exists():
                net=original('02_mi_level_task_grid','05_plot_preliminary_network_levels.py','network_eval')
                genes=pd.read_csv(WORK/'inputs/network/genes.csv').gene;ix=pd.Index(genes).get_indexer(panel.gene)
                np.save(cache,net.standardized_correlation(sparse.load_npz(WORK/'inputs/network/query_pool.npz'),ix))
            corr=np.load(folder/'panel_correlation.npy');ref=np.load(cache);up=np.triu_indices(len(panel),1);a=corr[up];b=ref[up];selected=abs(a)>=.25;truth=abs(b)>=.25;correct=selected&truth&(np.sign(a)==np.sign(b))
            for name,value in [('edge_precision',correct.sum()/max(selected.sum(),1)),('edge_recall',correct.sum()/max(truth.sum(),1)),('unsupported_edge_fraction',np.sum(selected&~truth)/max(selected.sum(),1)),('edge_spearman',spearmanr(a,b).statistic),('n_edges',selected.sum())]:metric(row,'panel_'+name,value,'Coexpression network','original_full_count_panel')
            for module in sorted(panel.module.unique()):
                ix=np.flatnonzero(panel.module==module);kw1=abs(corr[np.ix_(ix,ix)]).sum(1);kw2=abs(ref[np.ix_(ix,ix)]).sum(1)
                metric(row,f'module_{module}_kWithin_pearson',pearsonr(kw1,kw2).statistic,'Coexpression network','original_full_count_panel')
    metrics=pd.DataFrame(measures);information_rows=pd.DataFrame(mirows)
    for table in (metrics,information_rows):
        table['input_rna_information']=table.view_id.map(global_points.I_empirical)
        for _,d in pd.read_csv(WORK/'manifests/snapshot_depths.csv').iterrows():
            match=table.view_id==f'snapshot_f{int(round(d.target_information_fraction_of_full_depth*100)):03d}'
            table.loc[match,'input_rna_information']=d.global_rna_information_fitted_at_realized_umi
    metrics.to_csv(out/'all_metrics.csv.gz',index=False);information_rows.to_csv(WORK/'01_information_scaling/information_points.csv.gz',index=False);pd.DataFrame(audits).to_csv(WORK/'manifests/training_audit.csv',index=False)
    # Average training seeds first, then thinning replicates, avoiding pseudo-replication.
    group=['cohort','design','depth_index','task','metric','target']
    by_view=metrics.groupby(group+['view_id'],dropna=False).agg(value=('value','mean'),training_seed_sd=('value','std'),input_rna_information=('input_rna_information','first'),U=('U','first')).reset_index()
    summary=by_view.groupby(group,dropna=False).agg(value=('value','mean'),thinning_sd=('value','std'),training_seed_sd=('training_seed_sd','mean'),n_thinning=('value','size'),input_rna_information=('input_rna_information','mean'),U=('U','mean')).reset_index();summary.to_csv(out/'depth_summary.csv',index=False)
    correlations=[]
    for keys,table in summary[summary.design=='scaling'].groupby(['cohort','task','metric','target']):
        if np.isfinite(table.value).all() and table.value.std()>0:
            sign=-1 if 'rmse' in keys[2] else 1
            correlations.append(dict(zip(['cohort','task','metric','target'],keys))|dict(pearson_r=pearsonr(table.input_rna_information,sign*table.value).statistic,n_depths=len(table),orientation=sign))
    pd.DataFrame(correlations).to_csv(out/'metric_information_correlations.csv',index=False)
    (out/'SUCCESS').write_text('validated\n')
if __name__=='__main__':main()
