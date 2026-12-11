"""Method-specific preprocessing adapters built on shared recipes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .io import RAW_MANIFEST, eligible_positive_count_cells, load_raw_matrix
from .preprocessing import RECIPES, RECIPE_VERSION, apply_recipe, select_hvgs_from_counts


@dataclass(frozen=True)
class AdapterSpec:
    method: str
    family: str
    recipe: str
    training_policy: str
    environment: str
    standard_pipeline: str
    native_preprocessing_owner: str = "benchmark"
    allows_native_cell_filtering: bool = False
    n_top_genes: int = 2000
    pca_components: int = 50


def _spec(method: str, family: str, recipe: str, policy: str, environment: str, pipeline: str, owner: str = "benchmark", allows_native_cell_filtering: bool = False) -> AdapterSpec:
    return AdapterSpec(method, family, recipe, policy, environment, pipeline, owner, allows_native_cell_filtering)


ADAPTERS = {
    # Linear/statistical
    "pca": _spec("pca", "linear", "scaled_log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Seurat-style library normalization, log1p, 2k HVGs, scaling"),
    "factor_analysis": _spec("factor_analysis", "linear", "scaled_log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Same standardized log-HVG input as PCA"),
    "ica": _spec("ica", "linear", "scaled_log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Same standardized log-HVG input as PCA"),
    "nmf": _spec("nmf", "linear", "log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Nonnegative library-normalized log1p 2k-HVG matrix"),
    "glmpca": _spec("glmpca", "count_factor", "raw_hvg_2000", "de_novo_per_matrix", "nonfoundation-r44", "Raw integer counts on count-derived 2k HVGs"),
    "zinbwave": _spec("zinbwave", "count_factor", "raw_hvg_2000", "de_novo_per_matrix", "nonfoundation-r44", "Raw integer counts on count-derived 2k HVGs; cells with zero counts after method-specific HVG selection are excluded because the ZINB likelihood is undefined for them", allows_native_cell_filtering=True),
    # Manifold/geometry: all receive the same conventional PCA-50 input.
    "umap": _spec("umap", "manifold", "pca50_log1p_hvg_2000", "transductive_per_matrix", "modern-scvi-py311", "Standard log-HVG-scale-PCA50 input"),
    "tsne": _spec("tsne", "manifold", "pca50_log1p_hvg_2000", "transductive_per_matrix", "modern-scvi-py311", "Standard log-HVG-scale-PCA50 input"),
    "phate": _spec("phate", "manifold", "pca50_log1p_hvg_2000", "transductive_per_matrix", "modern-scvi-py311", "Standard log-HVG-scale-PCA50 input"),
    "diffusion_maps": _spec("diffusion_maps", "manifold", "pca50_log1p_hvg_2000", "transductive_per_matrix", "modern-scvi-py311", "Standard log-HVG-scale-PCA50 input"),
    "spectral_embedding": _spec("spectral_embedding", "manifold", "pca50_log1p_hvg_2000", "transductive_per_matrix", "modern-scvi-py311", "Standard log-HVG-scale-PCA50 input"),
    # Traditional neural/count models.
    "autoencoder": _spec("autoencoder", "neural", "scaled_log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Scaled log1p 2k-HVG input"),
    "simclr": _spec("simclr", "contrastive", "log1p_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Nonnegative log1p 2k-HVG input before stochastic gene masking"),
    "scvi": _spec("scvi", "count_vae", "raw_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Raw count-derived 2k HVGs; scVI owns library-size likelihood"),
    "ldvae": _spec("ldvae", "count_vae", "raw_hvg_2000", "de_novo_per_matrix", "modern-scvi-py311", "Raw count-derived 2k HVGs; LDVAE owns library-size likelihood"),
    "dca": _spec("dca", "denoising_autoencoder", "raw_all_genes", "de_novo_per_matrix", "concerto-dca-tf24", "Raw counts; official DCA performs filtering, size factors, normalization, and log1p", "official_dca"),
    "scdha": _spec("scdha", "neural", "log2p1_all_genes", "de_novo_per_matrix", "nonfoundation-r44", "Official scDHA example log2(count+1); scDHA then performs native gene filtering", "official_scdha"),
    "scscope": _spec("scscope", "neural", "log1p_hvg_2000", "de_novo_per_matrix", "legacy-tf115", "Library-normalized log1p 2k-HVG matrix"),
    "saucie": _spec("saucie", "neural", "log1p_hvg_2000", "de_novo_per_matrix", "legacy-tf115", "Library-normalized log1p 2k-HVG matrix"),
    "graph_sc": _spec("graph_sc", "graph", "log1p_hvg_2000", "transductive_per_matrix", "graphsc-py38", "Library-normalized log1p 2k-HVG matrix for graph construction; official graph construction may remove cells unsupported after gene filtering", allows_native_cell_filtering=True),
    "concerto": _spec("concerto", "contrastive", "raw_all_genes", "de_novo_per_matrix", "concerto-dca-tf24", "Raw counts passed to official Concerto normalization/log1p; official preprocessing may remove cells unsupported after its min-cells gene filter", "benchmark_concerto_compatibility", allows_native_cell_filtering=True),
}


for method, environment in {
    "scgpt": "foundation-scgpt",
    "geneformer": "foundation-geneformer",
    "scimilarity": "foundation-scimilarity",
    "uce": "foundation-uce",
    "scfoundation": "foundation-scfoundation",
    "state": "foundation-state",
    "scprint2": "foundation-scprint2",
    "transcriptformer": "foundation-transcriptformer",
    "tahoe_x1": "foundation-tahoe-x1",
    "cellplm": "foundation-cellplm",
    "nicheformer": "foundation-nicheformer",
}.items():
    ADAPTERS[method] = _spec(
        method,
        "foundation",
        "official_raw_counts",
        "frozen_pretrained",
        environment,
        "Preserve raw counts and identifiers; checkpoint-native code owns vocabulary mapping, normalization, tokenization, and pooling",
        f"official_{method}",
        allows_native_cell_filtering=True,
    )


class MethodAdapter:
    """Prepare one canonical raw matrix according to a method's declared recipe."""

    def __init__(self, spec: AdapterSpec):
        self.spec = spec

    def prepare(
        self,
        manifest_index: int,
        feature_policy: str = "native_independent",
        manifest_path: Path = RAW_MANIFEST,
    ) -> tuple[pd.Series, ad.AnnData]:
        if feature_policy not in {"native_independent", "fixed_full_depth"}:
            raise ValueError("feature_policy must be native_independent or fixed_full_depth")
        row, raw = load_raw_matrix(manifest_index, manifest_path=manifest_path)
        original_cells = raw.obs_names.to_numpy(dtype=str)
        eligible = eligible_positive_count_cells(raw)
        eligible_cells = original_cells[eligible]
        raw_eligible = raw[eligible].copy()
        recipe = RECIPES[self.spec.recipe]

        selected_genes = None
        feature_reference = str(row["sample_id"])
        if recipe.uses_hvg and feature_policy == "fixed_full_depth":
            manifest = pd.read_csv(manifest_path)
            full_rows = manifest.loc[manifest["rho"].eq(1.0)]
            if len(full_rows) != 1:
                raise ValueError("Raw manifest must contain exactly one full-depth matrix")
            reference_index = int(full_rows.iloc[0]["manifest_index"])
            reference_row, reference = load_raw_matrix(reference_index, manifest_path=manifest_path)
            reference = reference[eligible_positive_count_cells(reference)].copy()
            selected_genes = select_hvgs_from_counts(reference, self.spec.n_top_genes)
            feature_reference = str(reference_row["sample_id"])

        prepared = apply_recipe(
            raw_eligible,
            recipe,
            selected_genes=selected_genes,
            n_top_genes=self.spec.n_top_genes,
            pca_components=self.spec.pca_components,
        )
        if not np.array_equal(prepared.obs_names.to_numpy(dtype=str), eligible_cells):
            raise ValueError("Preprocessing changed eligible cell order or membership")
        metadata = {
            **asdict(self.spec),
            "recipe_version": RECIPE_VERSION,
            "feature_policy": feature_policy,
            "feature_reference_sample": feature_reference,
            "sample_id": str(row["sample_id"]),
            "manifest_index": int(row["manifest_index"]),
            "rho": float(row["rho"]),
            "replicate": int(row["replicate"]),
            "input_matrix_file": str(row["matrix_file"]),
            "input_matrix_content_sha256": str(row["matrix_content_sha256"]),
            "n_input_cells": int(raw.n_obs),
            "n_eligible_cells": int(raw_eligible.n_obs),
            "n_zero_count_cells_excluded": int((~eligible).sum()),
            "n_input_genes": int(raw.n_vars),
            "n_prepared_genes": int(prepared.n_vars),
            "prepared_X_semantics": recipe.description,
            "counts_layer_preserved": "counts" in prepared.layers,
            "target_modalities_used": False,
            "labels_used": False,
        }
        prepared.uns["representation_preprocessing"] = metadata
        return row, prepared


def adapter_for_method(method: str) -> MethodAdapter:
    key = method.lower().replace("-", "_")
    aliases = {
        "fa": "factor_analysis",
        "diffmap": "diffusion_maps",
        "spectral": "spectral_embedding",
        "glm_pca": "glmpca",
        "zinb_wave": "zinbwave",
        "t_sne": "tsne",
        "scprint_2": "scprint2",
        "scscope_cpu": "scscope",
    }
    key = aliases.get(key, key)
    if key not in ADAPTERS:
        raise KeyError(f"Unknown method {method!r}; choices: {', '.join(sorted(ADAPTERS))}")
    return MethodAdapter(ADAPTERS[key])
