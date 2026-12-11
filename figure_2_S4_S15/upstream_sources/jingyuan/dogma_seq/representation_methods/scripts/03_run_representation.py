#!/usr/bin/env python
"""Generate one native representation for one raw-matrix manifest row."""

from __future__ import annotations

import argparse
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))

from dogma_repr.adapters import adapter_for_method  # noqa: E402
from dogma_repr.io import representation_output_path  # noqa: E402
from dogma_repr.representations import DEFAULT_SEED, save_representation  # noqa: E402


READY_METHODS = {
    "pca",
    "factor_analysis",
    "ica",
    "nmf",
    "umap",
    "tsne",
    "phate",
    "diffusion_maps",
    "spectral_embedding",
    "scvi",
    "ldvae",
    "autoencoder",
    "simclr",
}


def dense_float32(matrix) -> np.ndarray:
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def fit(method: str, prepared, seed: int) -> tuple[np.ndarray, dict]:
    if method in {"autoencoder", "simclr"}:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        if not torch.cuda.is_available():
            raise RuntimeError(f"{method} runner requires a requested CUDA GPU")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x = torch.from_numpy(dense_float32(prepared.X))
        loader = DataLoader(
            TensorDataset(x), batch_size=256, shuffle=True,
            generator=torch.Generator().manual_seed(seed), num_workers=0,
        )
        input_dim = int(x.shape[1])
        encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Linear(512, 128),
            nn.ReLU(), nn.Linear(128, 50),
        ).cuda()
        epochs = 50
        if method == "autoencoder":
            decoder = nn.Sequential(
                nn.Linear(50, 128), nn.ReLU(), nn.Linear(128, 512),
                nn.ReLU(), nn.Linear(512, input_dim),
            ).cuda()
            optimizer = torch.optim.Adam(
                list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3,
            )
            for _ in range(epochs):
                encoder.train(); decoder.train()
                for (batch,) in loader:
                    batch = batch.cuda(non_blocking=True)
                    loss = nn.functional.mse_loss(decoder(encoder(batch)), batch)
                    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            objective = "MSE reconstruction"
        else:
            projector = nn.Sequential(
                nn.Linear(50, 128), nn.ReLU(), nn.Linear(128, 50),
            ).cuda()
            optimizer = torch.optim.Adam(
                list(encoder.parameters()) + list(projector.parameters()), lr=1e-3,
            )
            temperature, mask_probability = 0.2, 0.15
            for _ in range(epochs):
                encoder.train(); projector.train()
                for (batch,) in loader:
                    batch = batch.cuda(non_blocking=True)
                    view1 = batch * (torch.rand_like(batch) >= mask_probability)
                    view2 = batch * (torch.rand_like(batch) >= mask_probability)
                    z1 = nn.functional.normalize(projector(encoder(view1)), dim=1)
                    z2 = nn.functional.normalize(projector(encoder(view2)), dim=1)
                    z = torch.cat([z1, z2], dim=0)
                    logits = z @ z.T / temperature
                    logits.fill_diagonal_(-torch.inf)
                    n = batch.shape[0]
                    labels = torch.cat([
                        torch.arange(n, 2 * n, device=z.device),
                        torch.arange(0, n, device=z.device),
                    ])
                    loss = nn.functional.cross_entropy(logits, labels)
                    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            objective = "NT-Xent with independent 15% gene masking"
        encoder.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, x.shape[0], 1024):
                chunks.append(encoder(x[start:start + 1024].cuda()).cpu().numpy())
        latent = np.concatenate(chunks, axis=0).astype(np.float32)
        return latent, {
            "implementation": "benchmark PyTorch MLP",
            "architecture": [input_dim, 512, 128, 50],
            "epochs": epochs, "batch_size": 256, "objective": objective,
            "package_versions": {"torch": torch.__version__},
        }

    if method in {"scvi", "ldvae"}:
        import scvi
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"{method} runner requires a requested CUDA GPU")
        scvi.settings.seed = seed
        model_class = scvi.model.SCVI if method == "scvi" else scvi.model.LinearSCVI
        model_class.setup_anndata(prepared, layer="counts")
        model = model_class(prepared, n_latent=10)
        model.train(
            max_epochs=100,
            accelerator="gpu",
            devices=1,
            early_stopping=True,
            enable_progress_bar=False,
        )
        latent = model.get_latent_representation()
        return np.asarray(latent, dtype=np.float32), {
            "package_versions": {"scvi-tools": scvi.__version__, "torch": torch.__version__},
            "model_class": model_class.__name__,
            "max_epochs": 100,
        }

    from sklearn.decomposition import FactorAnalysis, FastICA, NMF, PCA
    from sklearn.manifold import SpectralEmbedding, TSNE

    method_metadata: dict = {}
    if method in {"umap", "tsne", "phate", "diffusion_maps", "spectral_embedding"}:
        matrix = np.asarray(prepared.obsm["X_pca"], dtype=np.float32)
    else:
        matrix = dense_float32(prepared.X)

    if method == "pca":
        model = PCA(n_components=50, svd_solver="randomized", random_state=seed)
        latent = model.fit_transform(matrix)
        method_metadata["explained_variance_ratio"] = model.explained_variance_ratio_.tolist()
    elif method == "factor_analysis":
        latent = FactorAnalysis(n_components=50, random_state=seed).fit_transform(matrix)
    elif method == "ica":
        latent = FastICA(n_components=50, whiten="unit-variance", max_iter=500, tol=1e-4, random_state=seed).fit_transform(matrix)
    elif method == "nmf":
        latent = NMF(n_components=50, init="nndsvda", max_iter=500, random_state=seed).fit_transform(matrix)
    elif method == "umap":
        import umap

        latent = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.5, metric="euclidean", random_state=seed).fit_transform(matrix)
    elif method == "tsne":
        latent = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(matrix)
    elif method == "phate":
        import phate

        latent = phate.PHATE(n_components=2, knn=15, random_state=seed, verbose=False).fit_transform(matrix)
    elif method == "diffusion_maps":
        import anndata as ad
        import scanpy as sc

        # Scanpy's symmetric single-cell diffusion operator is substantially
        # more stable here than pydiffmap's nonsymmetric ARPACK solve, which
        # did not converge on the 21,902-cell full-depth matrix.
        graph = ad.AnnData(X=matrix)
        sc.pp.neighbors(graph, n_neighbors=15, use_rep="X", random_state=seed)
        sc.tl.diffmap(graph, n_comps=21, random_state=seed)
        latent = np.asarray(graph.obsm["X_diffmap"][:, 1:21], dtype=np.float32)
        method_metadata.update({
            "implementation": "scanpy.tl.diffmap",
            "n_neighbors": 15,
            "trivial_component_excluded": True,
            "package_versions": {"scanpy": sc.__version__},
        })
    elif method == "spectral_embedding":
        latent = SpectralEmbedding(n_components=20, n_neighbors=15, affinity="nearest_neighbors", random_state=seed).fit_transform(matrix)
    else:
        raise KeyError(method)
    return np.asarray(latent, dtype=np.float32), method_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=sorted(READY_METHODS))
    parser.add_argument("--manifest-index", required=True, type=int)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    adapter = adapter_for_method(args.method)
    row, prepared = adapter.prepare(args.manifest_index)
    output = representation_output_path(args.method, str(row["sample_id"]))
    if output.exists() and not args.overwrite:
        print(f"SKIP existing {output}")
        return

    started = time.time()
    latent, method_metadata = fit(args.method, prepared, args.seed)
    elapsed = time.time() - started
    prep = dict(prepared.uns["representation_preprocessing"])
    metadata = {
        **prep,
        **method_metadata,
        "method": args.method,
        "seed": int(args.seed),
        "deterministic_requested": True,
        "native_dimension": int(latent.shape[1]),
        "transductive": prep["training_policy"] == "transductive_per_matrix",
        "runtime_seconds": elapsed,
        "peak_rss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "python": platform.python_version(),
        "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
    }
    saved = save_representation(output, latent, prepared.obs_names.to_numpy(dtype=str), metadata)
    print(f"SUCCESS method={args.method} sample={row['sample_id']} shape={latent.shape} seconds={elapsed:.1f}")
    print(saved["output_file"])


if __name__ == "__main__":
    main()
