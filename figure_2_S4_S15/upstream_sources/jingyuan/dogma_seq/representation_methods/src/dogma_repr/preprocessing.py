"""Reusable, versioned preprocessing recipes for DOGMA-seq representations."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp


RECIPE_VERSION = "1.0.0"


@dataclass(frozen=True)
class Recipe:
    name: str
    uses_hvg: bool
    normalize_log1p: bool = False
    log2p1: bool = False
    scale: bool = False
    compute_pca: bool = False
    description: str = ""


RECIPES = {
    "raw_all_genes": Recipe(
        "raw_all_genes", False,
        description="Raw integer counts; only zero-total cells are excluded.",
    ),
    "raw_hvg_2000": Recipe(
        "raw_hvg_2000", True,
        description="Raw integer counts restricted to 2,000 count-derived HVGs.",
    ),
    "log1p_hvg_2000": Recipe(
        "log1p_hvg_2000", True, normalize_log1p=True,
        description="Library-size normalize to 10,000, log1p, then retain 2,000 HVGs.",
    ),
    "log1p_all_genes": Recipe(
        "log1p_all_genes", False, normalize_log1p=True,
        description="Library-size normalize to 10,000 and log1p all genes.",
    ),
    "log2p1_all_genes": Recipe(
        "log2p1_all_genes", False, log2p1=True,
        description="Apply log2(count + 1) to all genes without library-size normalization.",
    ),
    "scaled_log1p_hvg_2000": Recipe(
        "scaled_log1p_hvg_2000", True, normalize_log1p=True, scale=True,
        description="Log-normalized 2,000-HVG expression, gene-scaled and clipped at 10 SD.",
    ),
    "pca50_log1p_hvg_2000": Recipe(
        "pca50_log1p_hvg_2000", True, normalize_log1p=True, scale=True, compute_pca=True,
        description="Standard scaled log1p-HVG pipeline followed by 50-component PCA.",
    ),
    "official_raw_counts": Recipe(
        "official_raw_counts", False,
        description="Raw eligible-cell counts; official model code owns vocabulary mapping and normalization.",
    ),
}


def _as_csr_counts(adata: ad.AnnData) -> sp.csr_matrix:
    matrix = sp.csr_matrix(adata.X, dtype=np.int32)
    matrix.sort_indices()
    return matrix


def select_hvgs_from_counts(counts_adata: ad.AnnData, n_top_genes: int = 2000) -> np.ndarray:
    """Select count-aware HVGs using the standard Seurat-v3 procedure."""
    candidate = counts_adata.copy()
    # Ultra-shallow matrices contain many genes observed in only one or two
    # cells, which create tied mean/variance points and a singular LOESS fit.
    # The conventional min_cells=3 gene filter is applied only to the HVG
    # candidate pool; the all-gene recipes still retain every feature.
    sc.pp.filter_genes(candidate, min_cells=3)
    if candidate.n_vars < n_top_genes:
        raise ValueError(
            f"Only {candidate.n_vars} genes pass min_cells=3; cannot select {n_top_genes} HVGs"
        )
    sc.pp.highly_variable_genes(
        candidate,
        n_top_genes=min(n_top_genes, candidate.n_vars),
        flavor="seurat_v3",
        span=0.5,
        subset=False,
        inplace=True,
    )
    mask = candidate.var["highly_variable"].to_numpy(dtype=bool)
    if mask.sum() < min(n_top_genes, candidate.n_vars):
        raise ValueError(f"HVG selection returned only {mask.sum()} genes")
    return candidate.var_names.to_numpy(dtype=str)[mask]


def apply_recipe(
    raw_eligible: ad.AnnData,
    recipe: Recipe,
    selected_genes: np.ndarray | None = None,
    n_top_genes: int = 2000,
    pca_components: int = 50,
) -> ad.AnnData:
    counts = _as_csr_counts(raw_eligible)
    prepared = ad.AnnData(
        X=counts.copy(),
        obs=raw_eligible.obs.copy(),
        var=raw_eligible.var.copy(),
    )
    prepared.layers["counts"] = counts.copy()

    if recipe.uses_hvg:
        genes = selected_genes
        if genes is None:
            genes = select_hvgs_from_counts(prepared, n_top_genes=n_top_genes)
        missing = np.setdiff1d(genes, prepared.var_names.to_numpy(dtype=str))
        if len(missing):
            raise ValueError(f"Selected feature set contains {len(missing)} missing genes")
        prepared = prepared[:, genes].copy()
        prepared.var["highly_variable"] = True

    if recipe.normalize_log1p:
        sc.pp.normalize_total(prepared, target_sum=1e4)
        sc.pp.log1p(prepared)
    if recipe.log2p1:
        if sp.issparse(prepared.X):
            prepared.X = prepared.X.astype(np.float32)
            prepared.X.data = np.log2(prepared.X.data + 1.0)
        else:
            prepared.X = np.log2(np.asarray(prepared.X, dtype=np.float32) + 1.0)
    if recipe.scale:
        sc.pp.scale(prepared, zero_center=True, max_value=10)
    if recipe.compute_pca:
        n_components = min(pca_components, prepared.n_obs - 1, prepared.n_vars - 1)
        if n_components < 2:
            raise ValueError("Too few cells or genes for PCA preprocessing")
        sc.tl.pca(prepared, n_comps=n_components, svd_solver="arpack", random_state=0)

    values = prepared.X.data if sp.issparse(prepared.X) else np.asarray(prepared.X)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Non-finite values produced by recipe {recipe.name}")
    return prepared
