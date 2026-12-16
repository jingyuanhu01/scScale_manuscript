"""Rebuild every nested prefix from the same pinned Census universe."""
from pathlib import Path
import importlib, sys, urllib.request, h5py
import numpy as np
import pandas as pd
import anndata as ad
import cellxgene_census as census
from scipy import sparse
from prepare import ROOT, PRE, J, digest, read, sha, write, raw

sys.path.insert(0,str(PRE/'scripts'))
sample=importlib.import_module('01_build_sampling_manifests')
download=importlib.import_module('02_download_nested_matrices')
recipe=read(ROOT/'sampling.json')
cache=PRE/'manifests/all_sctab/eligible_sctab_obs.parquet'
catalog=J/'c2s_description_pipeline/census_datasets_2023-05-15.parquet'

def positions(ids,seed):
    pos=np.random.default_rng(seed).choice(len(ids),222000,replace=False)
    free=np.ones(len(ids),bool)
    for n,start in [(888000,202609260),(1600000,202609290),(3200000,202610060),
                    (6400000,202610080),(12800000,202610170)]:
        free[pos]=False
        extra=np.random.default_rng(start+seed).choice(np.flatnonzero(free),n-len(pos),replace=False)
        pos=np.r_[pos,extra]
    assert digest(ids[pos])==recipe['seeds'][seed]
    return pos

def main(seed):
    if not cache.exists():
        obs,meta=sample.eligible_sctab_obs()
        cache.parent.mkdir(parents=True,exist_ok=True)
        write(cache.with_suffix('.json'),meta)
        obs.to_parquet(cache,index=False)
        del obs
    ids=pd.read_parquet(cache,columns=['soma_joinid']).soma_joinid.to_numpy()
    assert digest(ids)==recipe['universe']
    order=ids[positions(ids,seed)]
    sizes=sorted({n for n,s in read(ROOT/'generation.json')['meta']['scgpt'] if s==seed})
    assert len(sizes)==14
    manifests=PRE/'manifests/nested'
    manifests.mkdir(parents=True,exist_ok=True)
    # The first n entries define the membership and order of each nested size.
    np.save(manifests/f'seed{seed}.npy',order)
    write(manifests/f'seed{seed}.json',dict(seed=seed,sizes=sizes,ordered_ids_sha256=digest(order)))
    folder=raw(seed).parent
    parts=folder/'parts'
    parts.mkdir(parents=True,exist_ok=True)
    feature=PRE/'sources/scTab/notebooks/store_creation/features.parquet'
    if not feature.exists():
        feature.parent.mkdir(parents=True,exist_ok=True)
        urllib.request.urlretrieve('https://raw.githubusercontent.com/theislab/scTab/5ede7f2ba1f9618b86924f2ff587931de18f4ada/notebooks/store_creation/features.parquet',feature)
    assert sha(feature)=='dd3ba56793678216d89217703e47e7955bfc09403110eb74d7c395f97a67501c'
    genes=pd.read_parquet(feature).gene_names.tolist()
    with census.open_soma(census_version=sample.CENSUS_VERSION) as db:
        if not catalog.exists():
            catalog.parent.mkdir(parents=True,exist_ok=True)
            db['census_info']['datasets'].read(column_names=['dataset_id','collection_id']).concat().to_pandas().to_parquet(catalog,index=False)
        gene_order=None
        start=0
        files=[]
        for n in sizes:
            while start<n:
                stop=min(n,start+50000)
                chunk=parts/f'{start}-{stop}.h5ad'
                files.append(chunk)
                if not chunk.exists():
                    wanted=order[start:stop]
                    a=census.get_anndata(census=db,organism='Homo sapiens',X_name='raw',
                        obs_coords=wanted.tolist(),var_value_filter=f'feature_name in {genes!r}',
                        column_names={'obs':list(download.OBS_COLUMNS),'var':['feature_id','feature_name','feature_length']})
                    a.obs_names=a.obs.soma_joinid.astype(str).to_numpy()
                    a.var_names=a.var.feature_id.astype(str).to_numpy()
                    a=a[wanted.astype(str)].copy()
                    assert a.n_vars==19331 and a.var_names.is_unique
                    a.obs['sampling_rank']=np.arange(start,stop)
                    a.obs_names='sctab_'+a.obs_names
                    a.X=sparse.csr_matrix(a.X,dtype=np.float32)
                    a.write_h5ad(chunk.with_suffix('.tmp'),compression='gzip')
                    chunk.with_suffix('.tmp').replace(chunk)
                with h5py.File(chunk) as block:
                    genes_in_block=block['var/feature_id'][:]
                    if gene_order is None:gene_order=genes_in_block
                    assert np.array_equal(genes_in_block,gene_order)
                    assert np.array_equal(block['obs/soma_joinid'][:],order[start:stop])
                start=stop
            out=folder/f'sctab_seed{seed}_n{n}_raw.h5ad'
            if not out.exists():
                tmp=out.with_suffix('.tmp.h5ad')
                ad.experimental.concat_on_disk(files,tmp)
                # AnnData 0.11 omits var columns by default. All blocks have identical genes.
                with h5py.File(files[0]) as first,h5py.File(tmp,'r+') as result:
                    del result['var']
                    first.copy('var',result)
                tmp.replace(out)
            with h5py.File(out) as h:
                assert np.array_equal(h['obs/soma_joinid'][:],order[:n])
                assert np.array_equal(h['var/feature_id'][:],gene_order)
            print('Validated',out,flush=True)

if __name__=='__main__':
    seed=int(sys.argv[1])
    assert seed in range(3)
    main(seed)
