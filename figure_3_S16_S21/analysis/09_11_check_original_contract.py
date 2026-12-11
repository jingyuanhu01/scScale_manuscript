"""Check the new MI implementation against actual scScale outputs and count views."""
import gzip
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from common import *
rows=[]
old=pd.read_csv(NATIVE/'05_representation_information_scaling/05_all_representation_mi_points.csv')
for task,folder in [('clustering','02_clustering_representations'),('pseudotime','03_pseudotime_representations'),('network','04_network_representations')]:
    target=pd.read_csv(NATIVE/f'{folder}/representations/molecular_reference.csv.gz').iloc[:,1:].to_numpy().T
    source=pd.read_csv(NATIVE/f'{folder}/representations/umi_01_rep_01.csv.gz').iloc[:,1:].to_numpy().T
    actual=information(source,target)['I_raw'];expected=float(old[(old.task==task)&(old.view_id=='umi_01_rep_01')].I_raw.iloc[0]);effective_rank=int(old[(old.task==task)&(old.view_id=='umi_01_rep_01')].r_eff.iloc[0]);assert effective_rank==source.shape[1]-1,(task,effective_rank,source.shape)
    rotation=np.linalg.qr(np.random.default_rng(12).normal(size=(source.shape[1],source.shape[1])))[0];rotated=information(source@rotation,target)['I_raw'];assert np.isclose(actual,rotated,rtol=1e-8,atol=1e-8)
    rows.append(dict(task=task,original_legacy_I_raw=expected,full_rank_I_raw=actual,requested_rank=source.shape[1],legacy_effective_rank=effective_rank,rotation_invariant_full_rank=True))
manifest=pd.read_csv(NATIVE/'01_log_umi_views/01_view_manifest.csv')
for vid in ('umi_01_rep_01','umi_12_rep_01'):
    with gzip.open(NATIVE/'01_log_umi_views'/manifest.set_index('view_id').loc[vid,'matrix_path'],'rb') as f:x=mmread(f).T.tocsr()
    y=sparse.load_npz(WORK/f'inputs/native/views/{vid}.npz');assert x.shape==y.shape and (x!=y).nnz==0
for cohort in ('native','deg','separation','network'):
    m=pd.read_csv(WORK/f'inputs/{cohort}/metadata.csv.gz');col='Cell_population' if 'Cell_population' in m else 'population';assert np.array_equal(m.Cell_type,m[col].map(collapse))
dump(WORK/'manifests/original_contract_validation.json',dict(mi_checks=rows,counts_match_original=True,labels_match_original_rule=True))
print('Original contracts passed')
