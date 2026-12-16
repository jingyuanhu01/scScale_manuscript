#!/usr/bin/env python
"""Basic QC, PCA, neighbors, UMAP, and metadata views for scTab seed 0."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path("@ROOT@/work/pretraining_cell_scaling")
INPUT = ROOT / "data" / "nested_raw" / "seed_0" / "sctab_seed0_n222000_raw.h5ad"
OUTPUT = ROOT / "outputs" / "sctab_seed0_n222000_umap.h5ad"
FIGURE_DIR = ROOT / "figures" / "sctab_seed0_n222000"
SUMMARY_DIR = ROOT / "outputs" / "sctab_seed0_n222000_summary"
SEED = 0


def collapse_top_categories(series: pd.Series, top_n: int) -> pd.Categorical:
    values = series.astype("string").fillna("missing")
    keep = set(values.value_counts().head(top_n).index)
    collapsed = values.where(values.isin(keep), "Other")
    ordered = list(values.value_counts().head(top_n).index)
    if (collapsed == "Other").any():
        ordered.append("Other")
    return pd.Categorical(collapsed, categories=ordered)


def save_umap(adata: sc.AnnData, color: str, title: str, filename: str, **kwargs: object) -> None:
    sc.pl.umap(
        adata,
        color=color,
        title=title,
        frameon=True,
        show=False,
        **kwargs,
    )
    figure = plt.gcf()
    figure.set_size_inches(10, 8)
    figure.savefig(FIGURE_DIR / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    sc.settings.seed = SEED
    sc.settings.n_jobs = 12

    adata = sc.read_h5ad(INPUT)
    adata.var["mt"] = adata.var["feature_name"].astype(str).str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, log1p=True)

    qc_columns = [
        "total_counts",
        "n_genes_by_counts",
        "pct_counts_mt",
        "log1p_total_counts",
        "log1p_n_genes_by_counts",
    ]
    adata.obs[qc_columns].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).T.to_csv(
        SUMMARY_DIR / "qc_summary.tsv", sep="\t"
    )

    for column in (
        "cell_type",
        "tissue_general",
        "tissue",
        "assay",
        "disease",
        "development_stage",
        "sex",
        "self_reported_ethnicity",
        "suspension_type",
        "dataset_id",
        "donor_id",
    ):
        adata.obs[column].astype("string").fillna("missing").value_counts().rename("n_cells").to_csv(
            SUMMARY_DIR / f"counts_by_{column}.tsv", sep="\t"
        )

    adata.obs["cell_type_top30"] = collapse_top_categories(adata.obs["cell_type"], 30)
    adata.obs["tissue_general_top30"] = collapse_top_categories(adata.obs["tissue_general"], 30)
    adata.obs["tissue_top30"] = collapse_top_categories(adata.obs["tissue"], 30)
    adata.obs["disease_top15"] = collapse_top_categories(adata.obs["disease"], 15)
    adata.obs["development_stage_top15"] = collapse_top_categories(adata.obs["development_stage"], 15)
    adata.obs["dataset_top20"] = collapse_top_categories(adata.obs["dataset_id"], 20)
    adata.obs["donor_top20"] = collapse_top_categories(adata.obs["donor_id"], 20)

    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(adata, n_top_genes=3_000, flavor="seurat", subset=False)
    sc.pp.pca(
        adata,
        n_comps=50,
        use_highly_variable=True,
        zero_center=True,
        random_state=SEED,
    )
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50, random_state=SEED)
    sc.tl.umap(adata, random_state=SEED, min_dist=0.3)

    variance = pd.DataFrame(
        {
            "pc": np.arange(1, len(adata.uns["pca"]["variance"]) + 1),
            "variance": adata.uns["pca"]["variance"],
            "variance_ratio": adata.uns["pca"]["variance_ratio"],
        }
    )
    variance.to_csv(SUMMARY_DIR / "pca_variance.tsv", sep="\t", index=False)

    views = (
        ("cell_type_top30", "Cell type (top 30; remainder grouped)", "umap_cell_type_top30.png", {}),
        ("tissue_general_top30", "General tissue (top 30)", "umap_tissue_general.png", {}),
        ("tissue_top30", "Tissue (top 30)", "umap_tissue.png", {}),
        ("assay", "10x assay", "umap_assay.png", {}),
        ("disease_top15", "Disease (top 15)", "umap_disease.png", {}),
        ("development_stage_top15", "Development stage (top 15)", "umap_development_stage.png", {}),
        ("sex", "Sex", "umap_sex.png", {}),
        ("self_reported_ethnicity", "Self-reported ethnicity", "umap_ethnicity.png", {}),
        ("suspension_type", "Suspension type", "umap_suspension.png", {}),
        ("dataset_top20", "Dataset (top 20)", "umap_dataset.png", {}),
        ("donor_top20", "Donor (top 20)", "umap_donor.png", {}),
        ("log1p_total_counts", "Log total counts", "umap_total_counts.png", {"cmap": "viridis"}),
        ("log1p_n_genes_by_counts", "Log detected genes", "umap_detected_genes.png", {"cmap": "viridis"}),
        ("pct_counts_mt", "Mitochondrial fraction (%)", "umap_pct_mito.png", {"cmap": "magma"}),
    )
    for color, title, filename, kwargs in views:
        save_umap(adata, color, title, filename, **kwargs)

    with PdfPages(FIGURE_DIR / "sctab_seed0_n222000_umap_atlas.pdf") as pdf:
        for _, title, filename, _ in views:
            image = plt.imread(FIGURE_DIR / filename)
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.imshow(image)
            ax.axis("off")
            fig.suptitle(title, fontsize=14)
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, column, label in zip(
        axes,
        ("total_counts", "n_genes_by_counts", "pct_counts_mt"),
        ("Total counts", "Detected genes", "Mitochondrial fraction (%)"),
    ):
        values = adata.obs[column].to_numpy()
        upper = np.nanquantile(values, 0.995)
        axis.hist(values[values <= upper], bins=80, color="#3267A8", edgecolor="white", linewidth=0.2)
        axis.set_title(label)
        axis.set_ylabel("Cells")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    fig.suptitle("scTab 222k seed 0: quality-control distributions", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "qc_distributions.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    adata.write_h5ad(OUTPUT, compression="gzip")
    run_summary = {
        "input": str(INPUT),
        "output": str(OUTPUT),
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_highly_variable_genes": int(adata.var["highly_variable"].sum()),
        "n_pcs": int(adata.obsm["X_pca"].shape[1]),
        "umap_seed": SEED,
        "figure_directory": str(FIGURE_DIR),
    }
    with (SUMMARY_DIR / "analysis_summary.json").open("w") as handle:
        json.dump(run_summary, handle, indent=2)
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
