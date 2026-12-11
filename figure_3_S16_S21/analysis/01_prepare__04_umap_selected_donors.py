#!/usr/bin/env python3
"""04: Build one uncorrected RNA UMAP and color it by biological/technical metadata."""

from __future__ import annotations

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.cluster import KMeans

from pipeline_config import OUTPUTS, SELECTION_SEED, SOURCE, VIEWS


INPUT = OUTPUTS / "03_testing_matrix"
OUTPUT = OUTPUTS / "04_basic_umap"
SEED = SELECTION_SEED
N_HVG = 2_000
N_PCS = 30
N_NEIGHBORS = 30

INK = "#202124"
MUTED = "#697077"
LIGHT = "#D9DEE3"
BLUE = "#3274A1"
GOLD = "#E5AE38"
ORANGE = "#E1812C"
PINK = "#C44E7A"


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_evaluation_metadata(cell_ids: pd.Index) -> pd.DataFrame:
    columns = [
        "Activation_pseudotime", "Cell_state", "Cluster_id", "Deconvolution_status",
        "Phase", "n_counts", "n_genes", "percent_mito",
    ]
    frames: list[pd.DataFrame] = []
    wanted = set(cell_ids.astype(str))
    for filename in VIEWS:
        dataset = ad.read_h5ad(SOURCE / filename, backed="r")
        available = [column for column in columns if column in dataset.obs.columns]
        keep = dataset.obs_names.astype(str).isin(wanted)
        frame = dataset.obs.loc[keep, available].copy()
        frame.index = dataset.obs_names[keep].astype(str)
        frames.append(frame)
        dataset.file.close()
    metadata = pd.concat(frames, axis=0)
    if metadata.index.duplicated().any():
        raise ValueError("Evaluation metadata contains duplicate cell identifiers")
    missing = cell_ids.difference(metadata.index)
    if len(missing):
        raise ValueError(f"Evaluation metadata is missing {len(missing)} selected cells")
    return metadata.reindex(cell_ids)


def build_adata() -> ad.AnnData:
    counts = sparse.load_npz(INPUT / "03_counts_all_genes.npz").tocsr()
    obs = pd.read_csv(INPUT / "03_metadata.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "03_genes.csv", dtype={"index": str})
    if counts.shape != (len(obs), len(genes)):
        raise ValueError("Count matrix, cell metadata, and gene metadata shapes disagree")
    if obs["cell_id"].duplicated().any() or genes["index"].duplicated().any():
        raise ValueError("Cell or gene identifiers are not unique")
    obs = obs.set_index("cell_id", drop=False)
    extra = load_evaluation_metadata(obs.index)
    overlap = sorted(set(obs.columns).intersection(extra.columns))
    if overlap:
        raise ValueError(f"Unexpected overlapping metadata columns: {overlap}")
    obs = obs.join(extra)
    var = genes.set_index("index", drop=False)
    adata = ad.AnnData(X=counts, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()

    matrix_umi = np.asarray(adata.X.sum(axis=1)).ravel()
    matrix_genes = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    adata.obs["matrix_total_umi"] = matrix_umi
    adata.obs["matrix_detected_genes"] = matrix_genes
    if "n_counts" in adata.obs:
        delta = np.abs(pd.to_numeric(adata.obs["n_counts"]) - matrix_umi)
        adata.obs["annotated_vs_matrix_umi_abs_delta"] = delta
        if np.nanmax(delta) > 10:
            raise ValueError(
                f"Annotated n_counts disagrees materially with the raw matrix by up to {delta.max()}"
            )
        print(
            "n_counts audit: "
            f"{int((delta > 0).sum())} cells differ; maximum absolute difference={float(delta.max())}",
            flush=True,
        )
    adata.obs["log10_total_umi"] = np.log10(matrix_umi + 1)
    adata.obs["time_hours"] = adata.obs["Time_point"].map(
        {"0h": 0.0, "16h": 16.0, "40h": 40.0, "5d": 120.0}
    )
    return adata


def categorical_order(adata: ad.AnnData) -> None:
    orders = {
        "Cell_type": ["CD4_Naive", "CD4_Memory"],
        "Donor": ["D359", "D380", "D382"],
        "Time_point": ["0h", "16h", "40h", "5d"],
        "Activation_level": ["Resting", "Lowly active", "Highly active"],
        "condition": ["resting_0h", "low_16h", "high_16h", "low_40h", "high_40h", "high_5d"],
        "Cell_culture_batch": ["B", "E"],
        "Sex": ["F", "M"],
        "Phase": ["G1", "S", "G2M"],
    }
    for column, order in orders.items():
        observed = set(adata.obs[column].dropna().astype(str))
        categories = [value for value in order if value in observed]
        categories.extend(sorted(observed.difference(categories)))
        adata.obs[column] = pd.Categorical(adata.obs[column].astype(str), categories=categories)


def compute_embedding(adata: ad.AnnData) -> ad.AnnData:
    sc.pp.normalize_total(adata, target_sum=10_000)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(
        adata, flavor="seurat", n_top_genes=N_HVG, batch_key="Donor", subset=False
    )
    hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.scale(hvg, max_value=10)
    sc.tl.pca(hvg, n_comps=50, svd_solver="arpack", random_state=SEED)
    sc.pp.neighbors(
        hvg, n_neighbors=N_NEIGHBORS, n_pcs=N_PCS, metric="cosine", random_state=SEED
    )
    sc.tl.umap(hvg, min_dist=0.30, spread=1.0, random_state=SEED)
    cluster = KMeans(n_clusters=12, random_state=SEED, n_init=20).fit_predict(
        hvg.obsm["X_pca"][:, :N_PCS]
    )
    hvg.obs["kmeans_12"] = pd.Categorical(cluster.astype(str), categories=[str(i) for i in range(12)])
    return hvg


def palette_for(column: str, categories: list[str]) -> dict[str, str]:
    explicit = {
        "Cell_type": {"CD4_Naive": BLUE, "CD4_Memory": ORANGE},
        "Donor": {"D359": BLUE, "D380": GOLD, "D382": PINK},
        "Time_point": {"0h": "#8A9097", "16h": BLUE, "40h": ORANGE, "5d": PINK},
        "Activation_level": {"Resting": "#8A9097", "Lowly active": GOLD, "Highly active": BLUE},
        "condition": {
            "resting_0h": "#8A9097", "low_16h": "#E7BE68", "high_16h": "#68A1C8",
            "low_40h": ORANGE, "high_40h": "#24567A", "high_5d": PINK,
        },
        "Cell_culture_batch": {"B": BLUE, "E": GOLD},
        "Sex": {"F": PINK, "M": BLUE},
        "Phase": {"G1": "#8A9097", "S": GOLD, "G2M": PINK},
    }
    if column in explicit:
        return {category: explicit[column].get(category, MUTED) for category in categories}
    colors = list(sc.pl.palettes.default_102)
    return {category: colors[index % len(colors)] for index, category in enumerate(categories)}


def style_axis(axis: plt.Axes, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=6)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_aspect("equal", adjustable="datalim")


def plot_categorical(axis: plt.Axes, adata: ad.AnnData, column: str, title: str,
                     legend_columns: int = 1, point_size: float = 4.0) -> None:
    xy = adata.obsm["X_umap"]
    values = adata.obs[column]
    categories = [str(value) for value in values.cat.categories]
    palette = palette_for(column, categories)
    value_strings = values.astype(str).to_numpy()
    colors = np.asarray([palette.get(value, LIGHT) for value in value_strings])
    draw_order = np.random.default_rng(SEED).permutation(adata.n_obs)
    axis.scatter(
        xy[draw_order, 0], xy[draw_order, 1], s=point_size, c=colors[draw_order],
        linewidths=0, alpha=0.82, rasterized=True,
    )
    style_axis(axis, title)
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=palette[category],
               markeredgewidth=0, markersize=5, label=category)
        for category in categories
    ]
    legend = axis.legend(
        handles=handles,
        frameon=False, bbox_to_anchor=(1.01, 0.5), loc="center left",
        fontsize=7.2, handletextpad=0.25, labelspacing=0.30,
        borderaxespad=0.0, ncol=legend_columns,
    )


def plot_continuous(axis: plt.Axes, adata: ad.AnnData, column: str, title: str,
                    cmap: str = "viridis") -> None:
    xy = adata.obsm["X_umap"]
    values = pd.to_numeric(adata.obs[column], errors="coerce").to_numpy()
    valid = np.isfinite(values)
    axis.scatter(xy[~valid, 0], xy[~valid, 1], s=4, c=LIGHT, linewidths=0, alpha=0.45, rasterized=True)
    if valid.any():
        low, high = np.nanpercentile(values[valid], [1, 99])
        points = axis.scatter(
            xy[valid, 0], xy[valid, 1], s=4, c=values[valid], cmap=cmap,
            vmin=low, vmax=high, linewidths=0, alpha=0.86, rasterized=True,
        )
        bar = plt.colorbar(points, ax=axis, fraction=0.035, pad=0.02)
        bar.ax.tick_params(labelsize=7, colors=MUTED, width=0.5)
        bar.outline.set_visible(False)
    style_axis(axis, title)


def figure_header(figure: plt.Figure, subtitle: str) -> None:
    figure.suptitle(
        "Three-donor T-cell atlas — uncorrected RNA UMAP",
        x=0.03, y=0.985, ha="left", va="top", fontsize=16, fontweight="bold", color=INK,
    )
    figure.text(0.03, 0.940, subtitle, ha="left", va="top", fontsize=9, color=MUTED)


def save_figure(figure: plt.Figure, stem: str) -> None:
    figure.savefig(OUTPUT / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(OUTPUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def make_figures(adata: ad.AnnData) -> list[str]:
    subtitle = (
        f"{adata.n_obs:,} cells; {N_HVG:,} donor-aware HVGs; {N_PCS} PCs; "
        f"k={N_NEIGHBORS}; no donor or batch correction"
    )
    outputs: list[str] = []

    biology = [
        ("Cell_type", "Broad cell type"), ("condition", "Experimental condition"),
        ("Time_point", "Time point"), ("Activation_level", "Activation level"),
        ("kmeans_12", "K-means cluster (k = 12)"), ("Phase", "Cell-cycle phase"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    figure.subplots_adjust(left=0.03, right=0.93, bottom=0.04, top=0.84, wspace=0.42, hspace=0.24)
    figure_header(figure, subtitle)
    for axis, (column, title) in zip(axes.flat, biology):
        plot_categorical(axis, adata, column, title)
    save_figure(figure, "04_umap_biology")
    outputs.extend(["04_umap_biology.png", "04_umap_biology.pdf"])

    technical = [
        ("Donor", "Donor", 1), ("Cell_culture_batch", "Cell-culture batch", 1),
        ("Sex", "Sex", 1), ("Sample_id", "Sample ID", 2),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(13, 10))
    figure.subplots_adjust(left=0.04, right=0.90, bottom=0.04, top=0.84, wspace=0.38, hspace=0.24)
    figure_header(figure, subtitle)
    for axis, (column, title, legend_columns) in zip(axes.flat, technical):
        adata.obs[column] = pd.Categorical(adata.obs[column].astype(str))
        plot_categorical(axis, adata, column, title, legend_columns=legend_columns)
    save_figure(figure, "04_umap_technical")
    outputs.extend(["04_umap_technical.png", "04_umap_technical.pdf"])

    continuous = [
        ("log10_total_umi", "Total UMI (log10)"),
        ("matrix_detected_genes", "Detected genes"),
        ("percent_mito", "Mitochondrial reads (%)"),
        ("Activation_pseudotime", "Published activation pseudotime"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 10))
    figure.subplots_adjust(left=0.04, right=0.94, bottom=0.04, top=0.84, wspace=0.26, hspace=0.24)
    figure_header(figure, subtitle)
    for axis, (column, title) in zip(axes.flat, continuous):
        plot_continuous(axis, adata, column, title)
    save_figure(figure, "04_umap_continuous")
    outputs.extend(["04_umap_continuous.png", "04_umap_continuous.pdf"])

    adata.obs["Cell_population"] = pd.Categorical(adata.obs["Cell_population"].astype(str))
    figure, axis = plt.subplots(figsize=(14, 9))
    figure.subplots_adjust(left=0.04, right=0.71, bottom=0.05, top=0.84)
    figure_header(figure, subtitle)
    plot_categorical(
        axis, adata, "Cell_population", "Fine cell population (study annotation)",
        legend_columns=3, point_size=5,
    )
    save_figure(figure, "04_umap_fine_population")
    outputs.extend(["04_umap_fine_population.png", "04_umap_fine_population.pdf"])
    return outputs


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "axes.titlecolor": INK, "text.color": INK,
        "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42,
    })
    adata = build_adata()
    categorical_order(adata)
    hvg = compute_embedding(adata)
    figures = make_figures(hvg)

    embedding_columns = [
        "cell_id", "Donor", "Cell_type", "Cell_population", "condition", "Time_point",
        "Activation_level", "Cell_culture_batch", "Sex", "Sample_id", "Phase",
        "Activation_pseudotime", "matrix_total_umi", "matrix_detected_genes", "percent_mito",
        "kmeans_12",
    ]
    embedding = hvg.obs[embedding_columns].copy()
    embedding.insert(1, "UMAP1", hvg.obsm["X_umap"][:, 0])
    embedding.insert(2, "UMAP2", hvg.obsm["X_umap"][:, 1])
    embedding.to_csv(OUTPUT / "04_umap_coordinates_metadata.csv.gz", index=False)

    hvg.write_h5ad(OUTPUT / "04_selected_three_donors_umap.h5ad", compression="gzip")
    panel_counts = []
    for column in [
        "Cell_type", "Donor", "condition", "Time_point", "Activation_level",
        "Cell_population", "Cell_culture_batch", "Sex", "Sample_id", "Phase", "kmeans_12",
    ]:
        for level, count in hvg.obs[column].value_counts(dropna=False).items():
            panel_counts.append({"field": column, "level": str(level), "cells": int(count)})
    pd.DataFrame(panel_counts).to_csv(OUTPUT / "04_panel_counts.csv", index=False)

    manifest = {
        "analysis": "uncorrected log-normalized RNA UMAP",
        "seed": SEED,
        "n_cells": int(hvg.n_obs),
        "n_genes_saved": int(hvg.n_vars),
        "n_hvg": N_HVG,
        "hvg_flavor": "seurat with Donor as batch_key",
        "normalization": "library-size normalize to 10,000 then log1p",
        "pca_components_computed": 50,
        "pca_components_used": N_PCS,
        "neighbors": N_NEIGHBORS,
        "neighbor_metric": "cosine",
        "umap_min_dist": 0.30,
        "batch_correction": "none",
        "exploratory_clustering": "k-means on 30 PCs, k=12, n_init=20",
        "n_cells_with_annotated_umi_difference": int(
            (hvg.obs["annotated_vs_matrix_umi_abs_delta"] > 0).sum()
        ),
        "max_annotated_vs_matrix_umi_abs_delta": float(
            hvg.obs["annotated_vs_matrix_umi_abs_delta"].max()
        ),
        "python": platform.python_version(),
        "scanpy": version("scanpy"),
        "anndata": version("anndata"),
        "outputs": figures,
    }
    manifest_path = OUTPUT / "04_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["umap_h5ad_sha256"] = sha256(OUTPUT / "04_selected_three_donors_umap.h5ad")
    manifest["coordinates_sha256"] = sha256(OUTPUT / "04_umap_coordinates_metadata.csv.gz")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
