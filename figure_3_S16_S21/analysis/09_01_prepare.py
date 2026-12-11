"""Materialize exact original count views, auditing distinct panel cohorts/splits."""
import gzip, shutil
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from common import *

def main():
    manifests=[];audits=[]
    depths=pd.read_csv(GRID/'results/01_clustering/01B_information_selected_depths.csv')
    native=pd.read_csv(NATIVE/'01_log_umi_views/01_view_manifest.csv')
    for cohort in ('native','deg','separation','network'):
        dest=WORK/'inputs'/cohort; (dest/'views').mkdir(parents=True,exist_ok=True)
        if cohort=='native':
            src=NATIVE/'01_log_umi_views'
            cells=pd.read_csv(src/'01_cells.csv.gz');genes=pd.read_csv(src/'01_genes.csv.gz').iloc[:,0].astype(str).to_numpy()
            meta=pd.read_csv(GRID/'inputs/03_testing_matrix/03_metadata.csv.gz').set_index('cell_id').loc[cells.cell_id].reset_index()
            with gzip.open(src/'01_fixed_molecular_reference_genes_by_cells.mtx.gz','rb') as f: ref=mmread(f).T.tocsr().astype('int32')
            anchor=native.loc[native.is_reference].iloc[0]
            with gzip.open(src/anchor.matrix_path,'rb') as f:pool=mmread(f).T.tocsr().astype('int32')
            input_sources=[src/'01_view_manifest.csv',src/'01_fixed_molecular_reference_genes_by_cells.mtx.gz']
        elif cohort=='deg':
            src=GRID/'inputs/03_testing_matrix';counts=sparse.load_npz(src/'03_counts_all_genes.npz').tocsr().astype('int32')
            meta=pd.read_csv(src/'03_metadata.csv.gz');genes=pd.read_csv(src/'03_genes.csv')['index'].astype(str).to_numpy()
            ref=thin(counts,.5,SEED+16);pool=(counts-ref).tocsr();pool.eliminate_zeros()
            input_sources=[src/'03_counts_all_genes.npz',src/'03_metadata.csv.gz',src/'03_genes.csv']
        elif cohort=='separation':
            src=GRID/'intermediate/02_panel_c_all_cells_16h';counts=sparse.load_npz(src/'02A_counts_2000_hvg.npz').tocsr().astype('int32')
            meta=pd.read_csv(src/'02A_metadata.csv.gz');genes=pd.read_csv(src/'02A_genes.csv.gz').iloc[:,0].astype(str).to_numpy()
            ref=thin(counts,.5,SEED);pool=(counts-ref).tocsr();pool.eliminate_zeros()
            input_sources=[src/'02A_counts_2000_hvg.npz',src/'02A_metadata.csv.gz']
        else:
            mod=original('02_mi_level_task_grid','05_plot_preliminary_network_levels.py','network_original')
            counts,meta,genes=mod.load_selected_counts();counts=counts.astype('int32');pool=counts;ref=None
            input_sources=[mod.PRIOR_PANEL,mod.GENE_EMBEDDING/'input/canogamez_16h_hvg_triples.tsv.gz']
            nodes=pd.read_csv(GRID/'results/05_coexpression_network/05F_network_nodes.csv')
            assert set(nodes.gene)<=set(genes)
            nodes.to_csv(dest/'frozen_network_nodes.csv',index=False)
        if 'cell_id' not in meta:meta['cell_id']=meta.iloc[:,0].astype(str)
        assert len(meta)==pool.shape[0] and len(genes)==pool.shape[1]
        assert not meta.cell_id.duplicated().any() and len(set(genes))==len(genes)
        if 'Cell_type' in meta:meta['original_Cell_type']=meta['Cell_type']
        col='Cell_population' if 'Cell_population' in meta else 'population'
        meta['Cell_type']=meta[col].map(collapse)
        assert set(TYPES if cohort in ('native','deg') else TYPES[:4])<=set(meta.Cell_type)
        meta.to_csv(dest/'metadata.csv.gz',index=False);pd.DataFrame({'gene':genes}).to_csv(dest/'genes.csv',index=False)
        sparse.save_npz(dest/'query_pool.npz',pool)
        if ref is not None:sparse.save_npz(dest/'molecular_reference.npz',ref)
        if cohort=='deg':
            markers=pd.read_csv(GRID/'results/03_deg/03D_fixed_marker_order.csv');assert set(markers.gene)<=set(genes)
            markers.to_csv(dest/'fixed_markers.csv',index=False)
        def save_view(view,vid,design,rate,seed,depth_index,rep=1,fraction=np.nan,is_reference=False):
            path=dest/'views'/f'{vid}.npz';sparse.save_npz(path,view)
            totals=np.asarray(view.sum(1)).ravel()
            row=dict(cohort=cohort,view_id=vid,design=design,sampling_rate=rate,thinning_seed=seed,depth_index=depth_index,umi_replicate=rep,information_fraction=fraction,is_reference=is_reference,n_cells=view.shape[0],n_genes=view.shape[1],U=float(np.median(totals)),zero_cells=int((totals==0).sum()),matrix_sha256=sha(path))
            manifests.append(row)
        if ref is not None:save_view(ref,'molecular_reference','reference',1,SEED,0,is_reference=True)
        for row in native.itertuples():
            if cohort=='native':
                with gzip.open(src/row.matrix_path,'rb') as f:view=mmread(f).T.tocsr().astype('int32')
            else:view=thin(pool,row.sampling_rate,int(row.seed))
            save_view(view,row.view_id,'scaling',row.sampling_rate,row.seed,row.depth_index,row.umi_replicate)
        for row in depths.itertuples():
            vid=f'snapshot_f{int(round(row.target_information_fraction_of_full_depth*100)):03d}'
            save_view(thin(pool,row.sampling_rate_of_query_pool,int(row.seed)),vid,'snapshot',row.sampling_rate_of_query_pool,row.seed,row.level_index,fraction=row.target_information_fraction_of_full_depth)
        audits.append(dict(cohort=cohort,shape=list(pool.shape),split='none: original network snapshot uses full counts' if ref is None else 'original disjoint molecule split',sources=[dict(path=str(p),sha256=sha(p)) for p in input_sources]))
    frame=pd.DataFrame(manifests);frame.to_csv(WORK/'manifests/views.csv',index=False)
    jobs=pd.concat([frame.assign(training_seed=s) for s in TRAIN_SEEDS],ignore_index=True)
    jobs.insert(0,'job_index',np.arange(len(jobs)));jobs.to_csv(WORK/'manifests/jobs.csv',index=False)
    depths.to_csv(WORK/'manifests/snapshot_depths.csv',index=False)
    dump(WORK/'manifests/input_audit.json',audits)
    shutil.copy2(BASE/'README.md',WORK/'manifests/original_figure3_README.md')
    provenance=[dict(path=str(p.relative_to(BASE)),sha256=sha(p)) for p in BASE.rglob('*') if p.is_file() and (p.suffix in ('.py','.R','.ipynb') or p.name.endswith('.csv'))]
    dump(WORK/'manifests/original_source_hashes.json',provenance)
    print(frame.groupby(['cohort','design']).size());print('Models:',len(jobs))
    (WORK/'manifests/PREPARED').write_text('validated\n')
if __name__=='__main__':main()
