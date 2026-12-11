#!/usr/bin/env python
"""Pinned-environment worker; communicates with the modern driver via NumPy files."""
import os, sys
from pathlib import Path
import numpy as np
import scipy.sparse as sp

method, work_arg, seed_arg = sys.argv[1:]
work, seed = Path(work_arg), int(seed_arg)
np.random.seed(seed)
x = sp.load_npz(work / "matrix.npz")
cells = np.load(work / "cells.npy", allow_pickle=False).astype(str)

if method == "dca":
    import anndata as ad
    from dca.api import dca
    # DCA's own API requires removal of genes that are all-zero in the current
    # thinned matrix. This is its documented input contract and leaves cells
    # and their ordering unchanged.
    expressed = np.asarray(x.sum(axis=0)).ravel() > 0
    adata = ad.AnnData(X=x[:, expressed].copy())
    adata.obs_names = cells
    dca(adata, mode="latent", ae_type="nb-conddisp", hidden_size=(64, 32, 64),
        epochs=300, early_stop=15, random_state=seed, verbose=False, copy=False)
    latent, output_cells = np.asarray(adata.obsm["X_dca"]), adata.obs_names.to_numpy(str)
elif method == "scscope":
    import scscope
    dense = x.toarray().astype(np.float32)
    model = scscope.train(dense, latent_code_dim=50, T=2, batch_size=64,
                          max_epoch=100, epoch_per_check=20)
    latent, _, _ = scscope.predict(dense, model)
    output_cells = cells
elif method == "saucie":
    source_root = Path(os.environ["SCSCALE_PROJECT"]) / 'singlecell_representation_models/sources'
    sys.path.insert(0, str(source_root))
    from saucie import Loader, SAUCIE
    dense = x.toarray().astype(np.float32)
    loader = Loader(dense, shuffle=True)
    model = SAUCIE(dense.shape[1])
    model.train(loader, steps=1000)
    latent = model.get_embedding(Loader(dense, shuffle=False))
    output_cells = cells
elif method == "graph_sc":
    import graph_sc.train as train
    dense = x.toarray().astype(np.float32)
    _, cell_idx = train.filter_data(dense, highly_genes=min(2000, dense.shape[1]))
    scores = train.fit(dense, Y=None, n_clusters=None, cluster_methods=[],
                       hidden=[50], nb_genes=min(2000, dense.shape[1]), epochs=10,
                       pca_size=50, plot=False)
    latent, output_cells = np.asarray(scores["features"]), cells[cell_idx]
elif method == "concerto":
    import anndata as ad
    source = Path(os.environ["SCSCALE_PROJECT"]) / 'singlecell_representation_models/sources/concerto'
    sys.path.insert(0, str(source))
    from concerto_function5_3 import preprocessing_rna, concerto_make_tfrecord, concerto_train_ref, concerto_test_ref
    adata = ad.AnnData(X=x.copy()); adata.obs_names = cells
    adata = preprocessing_rna(adata, min_features=1, min_cells=3,
                              n_top_features=None, is_hvg=False, log=True)
    tf_path = str(work / "tfrecord") + "/"
    weights = str(work / "weights") + "/"
    concerto_make_tfrecord(adata, tf_path=tf_path, batch_col_name=None)
    params = {"batch_size": 32, "epoch": 3, "lr": 1e-5}
    concerto_train_ref(tf_path, weights, super_parameters=params)
    latent, ids = concerto_test_ref(weights, tf_path, super_parameters={"batch_size": 128, "epoch": 1, "lr": 1e-5, "drop_rate": 0.1})
    output_cells = np.asarray([v.decode() if isinstance(v, bytes) else str(v) for v in ids])
else:
    raise KeyError(method)

np.save(work / "latent.npy", np.asarray(latent, dtype=np.float32), allow_pickle=False)
np.save(work / "output_cells.npy", np.asarray(output_cells, dtype=str), allow_pickle=False)
