"""Extract original task representations and analogous gene-level summaries."""
import argparse, os
os.environ.setdefault('MPLBACKEND','Agg')
import anndata as ad
import scanpy as sc
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from common import *

def balanced(expression,meta,totals):
    result=np.empty((expression.shape[1],len(TYPES)))
    for j,label in enumerate(TYPES):
        donor_values=[]
        for donor in meta.Donor.unique():
            condition_values=[]
            for condition in meta.condition.unique():
                use=(meta.Cell_type==label)&(meta.Donor==donor)&(meta.condition==condition)
                if use.sum()<3:continue
                library=totals[use].sum()
                if library<=0:raise ValueError('Zero pseudobulk library')
                proportion=(expression[use]*totals[use,None]).sum(0)/library
                condition_values.append(np.log2(1+1e6*proportion))
            if condition_values:donor_values.append(np.mean(condition_values,axis=0))
        assert len(donor_values)==3
        result[:,j]=np.mean(donor_values,axis=0)
    return result

def run(index):
    row=pd.read_csv(WORK/'manifests/jobs.csv').iloc[index];out=output_path(row)
    if (out/'FEATURES_SUCCESS').exists() and os.environ.get('F3S_FORCE_FEATURES')!='1':return
    assert (out/'SUCCESS').exists()
    data_dir=WORK/'inputs'/row.cohort;meta=pd.read_csv(data_dir/'metadata.csv.gz');genes=pd.read_csv(data_dir/'genes.csv').gene.astype(str).to_numpy(dtype=str)
    bundle=np.load(out/'latent.npz');z=bundle['scores'];assert np.array_equal(bundle['cell_id'],meta.cell_id.astype(str))
    if row.cohort=='native':
        cluster=KMeans(n_clusters=5,n_init=100,random_state=SEED+2200).fit_predict(z)
        cluster_basis=basis(np.eye(5)[cluster],4)
        original_dpt=original('01_information_scaling','03_generate_pseudotime_representations.py','old_dpt')
        root=pd.read_csv(NATIVE/'03_pseudotime_representations/03_representation_summary.csv').root_cell.iloc[0]
        root_index=int(np.flatnonzero(meta.cell_id.astype(str).to_numpy()==str(root))[0])
        pt=original_dpt.diffusion_pseudotime(z,root_index);ptbasis,_=original_dpt.spline_representation(pt)
        expression=np.load(out/'decoded.npz')['expression']
        graphmod=original('01_information_scaling','04_generate_network_representations.py','old_network')
        adjusted=graphmod.donor_standardize(np.log1p(1e4*expression),meta.Donor.astype(str).to_numpy())
        graph=(adjusted.T@adjusted).astype('float64')/(len(meta)-meta.Donor.nunique());graph=(graph+graph.T)/2;np.fill_diagonal(graph,0)
        eigenvalues,vectors=eigsh(graph,k=8,which='LM',tol=1e-6,v0=np.linspace(1,2,len(genes)))
        vectors=vectors[:,np.argsort(abs(eigenvalues))[::-1]];vectors-=vectors.mean(0);network_basis=np.linalg.qr(vectors,mode='reduced')[0]
        np.savez_compressed(out/'features.npz',clusters=cluster,clustering=cluster_basis,pseudotime=pt,pseudotime_basis=ptbasis.T,network=network_basis,edges=graph[np.triu_indices(len(genes),1)].astype('float32'),latent=basis(z,30))
        for task,values,entities in [('clustering',cluster_basis,meta.cell_id),('pseudotime',ptbasis.T,meta.cell_id),('network',network_basis,genes),('latent',basis(z,30),meta.cell_id)]:
            frame=pd.DataFrame(values.T,columns=np.asarray(entities,dtype=str));frame.insert(0,'dimension',[f'dimension_{i+1}' for i in range(values.shape[1])]);frame.to_csv(out/f'{task}_representation.csv.gz',index=False)
        # Labels are used only for evaluation, never to learn the scVI representation.
        neighbors=NearestNeighbors(n_neighbors=31,metric='cosine').fit(z).kneighbors(z,return_distance=False)[:,1:]
        labels=meta.Cell_type.to_numpy();purity=np.mean(labels[neighbors]==labels[:,None])
        prediction=np.array([pd.Series(labels[n]).value_counts().index[0] for n in neighbors])
        ct_purity=sum(pd.Series(labels[cluster==c]).value_counts().max() for c in np.unique(cluster))/len(labels)
        dump(out/'label_metrics.json',dict(cell_type_cluster_purity=float(ct_purity),neighborhood_purity=float(purity),knn_balanced_accuracy=float(balanced_accuracy_score(labels,prediction))))
        if row.design=='snapshot':
            a=ad.AnnData(X=z);sc.pp.neighbors(a,n_neighbors=30,use_rep='X',metric='cosine',random_state=int(row.thinning_seed));sc.tl.umap(a,min_dist=.3,spread=1,random_state=int(row.thinning_seed));np.save(out/'umap.npy',a.obsm['X_umap'])
    elif row.cohort=='deg':
        counts=sparse.load_npz(view_path(row));totals=np.asarray(counts.sum(1)).ravel()
        means=balanced(np.load(out/'decoded.npz')['expression'],meta,totals)
        np.savez_compressed(out/'balanced_expression.npz',expression=means,gene=genes,cell_type=np.array(TYPES))
    elif row.cohort=='separation':
        from itertools import combinations
        labels=meta.Cell_type.astype(str).to_numpy();donors=meta.Donor.astype(str).to_numpy();frames=[];metrics=[]
        for left,right in combinations(TYPES[:4],2):
            use=np.isin(labels,(left,right));zz=z[use];yy=(labels[use]==right).astype(int);dd=donors[use];scores=np.empty(len(yy))
            for train,test in GroupKFold(n_splits=5).split(zz,yy,dd):
                mean=zz[train].mean(0);sd=zz[train].std(0);sd[sd<=0]=1
                train_z=np.clip((zz[train]-mean)/sd,-10,10);test_z=np.clip((zz[test]-mean)/sd,-10,10)
                model=LogisticRegression(class_weight='balanced',solver='liblinear',random_state=SEED,max_iter=2000).fit(train_z,yy[train])
                scale=max(model.decision_function(train_z).std(),1e-10);scores[test]=model.decision_function(test_z)/scale
            metrics.append(dict(pair=f'{left} vs {right}',roc_auc=roc_auc_score(yy,scores),average_precision=average_precision_score(yy,scores),balanced_accuracy=balanced_accuracy_score(yy,scores>=0),score_separation=(scores[yy==1].mean()-scores[yy==0].mean())/np.sqrt(.5*(scores[yy==1].var()+scores[yy==0].var()))))
            if row.design=='snapshot':frames.append(pd.DataFrame(dict(cell_id=meta.cell_id[use],Cell_type=labels[use],pair=f'{left} vs {right}',score=scores)))
        pd.DataFrame(metrics).to_csv(out/'separation_metrics.csv',index=False)
        if frames:pd.concat(frames).to_csv(out/'separation_scores.csv.gz',index=False)
    else:
        panel=pd.read_csv(data_dir/'frozen_network_nodes.csv');idx=pd.Index(genes).get_indexer(panel.gene);assert (idx>=0).all()
        expression=np.load(out/'decoded.npz')['expression'][:,idx].astype('float64');expression*=1e4/np.maximum(expression.sum(1,keepdims=True),1e-12)
        values=np.log1p(expression);values-=values.mean(0);sd=values.std(0);sd[sd<=0]=1;values/=sd
        correlation=np.clip(np.cov(values,rowvar=False,ddof=1),-1,1);np.fill_diagonal(correlation,0)
        np.save(out/'panel_correlation.npy',correlation)
    (out/'FEATURES_SUCCESS').write_text('validated\n');print('Features',index,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    if a.pilot:
        os.environ['F3S_PILOT']='1'
        jobs=pd.read_csv(WORK/'manifests/jobs.csv')
        for i in jobs[(jobs.training_seed==0)&(jobs.view_id=='snapshot_f015')].job_index:run(int(i))
    else:run(a.index if a.index is not None else scheduler_index())
