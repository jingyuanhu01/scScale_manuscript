#!/usr/bin/env python3
"""Exploratory covariance-spectral gene embeddings for CanoGamez 16 h CD4 cells."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import orthogonal_procrustes


ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
WORK = ROOT / "jingyuan/tcell_gene_embedding"
INPUT = WORK / "input"
OUTPUT = WORK / "outputs"

FRACTIONS = (0.01, 0.05, 0.20, 1.00)
POPULATIONS = ("TN 16h", "TCM 16h", "TEM 16h", "TEMRA 16h")
N_PER_POPULATION = 2500
N_GENES = 160
SEED = 20260718

ANCHOR_GENES = (
    "TCF7", "CCR7", "LTB", "IL7R", "MAL", "LEF1",
    "GZMK", "CCL5", "NKG7", "GZMB", "PRF1", "GNLY",
    "IFIT1", "IFIT3", "ISG15", "MX1", "STAT1", "IRF7",
    "TNFRSF4", "IL2RA", "CTLA4", "FOXP3", "TIGIT",
    "HSPA1A", "HSP90AA1", "FOS", "JUN", "DUSP1", "NFKBIA",
    "CD3D", "CD3E", "TRBC1", "TRBC2", "LCK", "LAT",
)

PALETTE = (
    "#2563eb", "#c2410c", "#7c3aed", "#0f766e",
    "#ca8a04", "#db2777", "#4d7c0f", "#475569",
    "#0891b2", "#9333ea",
)


def load_selected_counts() -> tuple[sparse.csr_matrix, pd.DataFrame, np.ndarray]:
    cells = pd.read_csv(INPUT / "canogamez_16h_cells.csv.gz")
    genes = pd.read_csv(INPUT / "canogamez_16h_genes.csv")["gene"].astype(str).to_numpy()
    rng = np.random.default_rng(SEED)

    chosen = []
    for population in POPULATIONS:
        pool = np.flatnonzero(cells["population"].to_numpy() == population)
        if len(pool) < N_PER_POPULATION:
            raise ValueError(f"{population} has only {len(pool)} cells")
        chosen.append(rng.choice(pool, size=N_PER_POPULATION, replace=False))
    selected = np.sort(np.concatenate(chosen))
    row_map = np.full(len(cells), -1, dtype=np.int32)
    row_map[selected] = np.arange(len(selected), dtype=np.int32)

    kept_rows, kept_cols, kept_values = [], [], []
    triple_path = INPUT / "canogamez_16h_hvg_triples.tsv.gz"
    for chunk in pd.read_csv(
        triple_path,
        sep="\t",
        compression="gzip",
        chunksize=2_000_000,
        dtype={"row": np.int32, "col": np.int16, "value": np.int16},
    ):
        mapped = row_map[chunk["row"].to_numpy()]
        keep = mapped >= 0
        if not np.any(keep):
            continue
        kept_rows.append(mapped[keep])
        kept_cols.append(chunk.loc[keep, "col"].to_numpy(dtype=np.int16))
        kept_values.append(chunk.loc[keep, "value"].to_numpy(dtype=np.int16))

    matrix = sparse.coo_matrix(
        (
            np.concatenate(kept_values),
            (np.concatenate(kept_rows), np.concatenate(kept_cols)),
        ),
        shape=(len(selected), len(genes)),
        dtype=np.float32,
    ).tocsr()
    return matrix, cells.iloc[selected].reset_index(drop=True), genes


def log_normalize(matrix: sparse.csr_matrix) -> np.ndarray:
    library = np.asarray(matrix.sum(axis=1)).ravel()
    valid = library > 0
    matrix = matrix[valid].astype(np.float32, copy=True)
    library = library[valid]
    matrix = sparse.diags(10_000.0 / library) @ matrix
    matrix.data = np.log1p(matrix.data)
    return matrix.toarray().astype(np.float32, copy=False)


def zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    sd = values.std()
    if not np.isfinite(sd) or sd == 0:
        return np.zeros_like(values)
    return (values - values.mean()) / sd


def select_gene_panel(
    normalized: np.ndarray, metadata: pd.DataFrame, genes: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame]:
    detected = (normalized > 0).mean(axis=0)
    total_variance = normalized.var(axis=0)
    population_means = np.vstack(
        [
            normalized[metadata["population"].to_numpy() == population].mean(axis=0)
            for population in POPULATIONS
        ]
    )
    between_variance = population_means.var(axis=0)
    score = 0.65 * zscore(between_variance) + 0.35 * zscore(total_variance)
    excluded = np.array(
        [
            gene.startswith(("MT-", "RPL", "RPS"))
            or gene.endswith(("-AS1", "-AS2"))
            for gene in genes
        ]
    )
    eligible = (detected >= 0.01) & (detected <= 0.95) & ~excluded
    ranked = np.flatnonzero(eligible)[np.argsort(score[eligible])[::-1]]

    anchors = [np.flatnonzero(genes == gene)[0] for gene in ANCHOR_GENES if np.any(genes == gene)]
    selected = []
    for index in anchors + ranked.tolist():
        if index not in selected:
            selected.append(int(index))
        if len(selected) == N_GENES:
            break
    selected = np.array(selected, dtype=int)

    panel = pd.DataFrame(
        {
            "gene": genes[selected],
            "source": ["anchor" if gene in ANCHOR_GENES else "reference_rank" for gene in genes[selected]],
            "detected_fraction": detected[selected],
            "total_variance": total_variance[selected],
            "between_population_variance": between_variance[selected],
            "selection_score": score[selected],
        }
    )
    return selected, panel


def gene_correlation(matrix: sparse.csr_matrix, gene_indices: np.ndarray) -> np.ndarray:
    normalized = log_normalize(matrix[:, gene_indices])
    correlation = np.corrcoef(normalized, rowvar=False)
    correlation[~np.isfinite(correlation)] = 0
    np.fill_diagonal(correlation, 1)
    return correlation


def correlation_affinity(correlation: np.ndarray, neighbors: int = 12) -> np.ndarray:
    affinity = np.clip(correlation, 0, None) ** 2
    np.fill_diagonal(affinity, 0)
    keep = np.zeros_like(affinity, dtype=bool)
    for row in range(len(affinity)):
        top = np.argpartition(affinity[row], -neighbors)[-neighbors:]
        keep[row, top] = True
    keep |= keep.T
    affinity *= keep
    affinity = np.maximum(affinity, affinity.T)
    return affinity


def spectral_embedding(correlation: np.ndarray, neighbors: int = 12) -> np.ndarray:
    affinity = correlation_affinity(correlation, neighbors=neighbors)
    degree = affinity.sum(axis=1)
    degree[degree <= 0] = 1
    normalized = affinity / np.sqrt(np.outer(degree, degree))
    eigenvalues, eigenvectors = np.linalg.eigh(normalized)
    order = np.argsort(eigenvalues)[::-1]
    # Skip the near-constant leading eigenvector.
    coordinates = eigenvectors[:, order[1:3]] * eigenvalues[order[1:3]]
    coordinates -= coordinates.mean(axis=0)
    return coordinates


def align_to_reference(coordinates: np.ndarray, reference: np.ndarray) -> np.ndarray:
    source = coordinates - coordinates.mean(axis=0)
    target = reference - reference.mean(axis=0)
    rotation, _ = orthogonal_procrustes(source, target)
    aligned = source @ rotation
    norm = np.linalg.norm(aligned)
    if norm > 0:
        aligned *= np.linalg.norm(target) / norm
    return aligned


def stratified_cell_indices(metadata: pd.DataFrame, fraction: float, seed: int) -> np.ndarray:
    if fraction == 1:
        return np.arange(len(metadata))
    rng = np.random.default_rng(seed)
    selected = []
    labels = metadata["population"].to_numpy()
    for population in POPULATIONS:
        pool = np.flatnonzero(labels == population)
        size = max(2, int(round(fraction * len(pool))))
        selected.append(rng.choice(pool, size=size, replace=False))
    return np.sort(np.concatenate(selected))


def thin_counts(matrix: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if fraction == 1:
        return matrix
    rng = np.random.default_rng(seed)
    thinned = matrix.copy()
    thinned.data = rng.binomial(thinned.data.astype(np.int32), fraction).astype(np.float32)
    thinned.eliminate_zeros()
    return thinned


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts, metadata, genes = load_selected_counts()
    full_normalized = log_normalize(counts)
    gene_indices, panel = select_gene_panel(full_normalized, metadata, genes)

    reference_correlation = gene_correlation(counts, gene_indices)
    reference_coordinates = spectral_embedding(reference_correlation)

    reference_affinity = correlation_affinity(reference_correlation)
    graph = nx.from_numpy_array(reference_affinity)
    communities = nx.algorithms.community.louvain_communities(
        graph, weight="weight", resolution=1.15, seed=SEED
    )
    modules = np.zeros(len(gene_indices), dtype=int)
    for module, members in enumerate(communities, start=1):
        modules[list(members)] = module
    # Re-number modules from left to right in the reference embedding.
    centers = {module: reference_coordinates[modules == module, 0].mean() for module in np.unique(modules)}
    remap = {module: rank + 1 for rank, module in enumerate(sorted(centers, key=centers.get))}
    modules = np.array([remap[module] for module in modules])
    n_modules = int(modules.max())
    panel["module"] = modules
    panel["full_x"] = reference_coordinates[:, 0]
    panel["full_y"] = reference_coordinates[:, 1]

    landmark_genes = ("HOPX", "FABP5", "FOS", "FOXP3", "ISG15", "NFKBIA")
    label_indices = [
        int(np.flatnonzero(panel["gene"].to_numpy() == gene)[0])
        for gene in landmark_genes
        if np.any(panel["gene"].to_numpy() == gene)
    ]

    embeddings: dict[tuple[str, float], np.ndarray] = {}
    summary_rows = []
    for fraction in FRACTIONS:
        umi_matrix = thin_counts(counts, fraction, SEED + int(fraction * 1000))
        umi_coordinates = spectral_embedding(gene_correlation(umi_matrix, gene_indices))
        embeddings[("UMI", fraction)] = (
            reference_coordinates if fraction == 1 else align_to_reference(umi_coordinates, reference_coordinates)
        )
        summary_rows.append(
            {
                "series": "UMI",
                "fraction": fraction,
                "n_cells": len(metadata),
                "median_panel_umi": float(np.median(np.asarray(umi_matrix[:, gene_indices].sum(axis=1)).ravel())),
            }
        )

        cell_indices = stratified_cell_indices(metadata, fraction, SEED + 10_000 + int(fraction * 1000))
        cell_coordinates = spectral_embedding(gene_correlation(counts[cell_indices], gene_indices))
        embeddings[("Cells", fraction)] = (
            reference_coordinates if fraction == 1 else align_to_reference(cell_coordinates, reference_coordinates)
        )
        summary_rows.append(
            {
                "series": "Cells",
                "fraction": fraction,
                "n_cells": len(cell_indices),
                "median_panel_umi": float(
                    np.median(np.asarray(counts[cell_indices][:, gene_indices].sum(axis=1)).ravel())
                ),
            }
        )

    all_coordinates = np.vstack(list(embeddings.values()))
    x_min, y_min = all_coordinates.min(axis=0)
    x_max, y_max = all_coordinates.max(axis=0)
    x_pad = 0.08 * (x_max - x_min)
    y_pad = 0.08 * (y_max - y_min)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), sharex=True, sharey=True)
    for row, series in enumerate(("UMI", "Cells")):
        for col, fraction in enumerate(FRACTIONS):
            ax = axes[row, col]
            coordinates = embeddings[(series, fraction)]
            for module in range(1, n_modules + 1):
                use = modules == module
                ax.scatter(
                    coordinates[use, 0],
                    coordinates[use, 1],
                    s=28,
                    color=PALETTE[module - 1],
                    alpha=0.82,
                    edgecolor="white",
                    linewidth=0.35,
                )
            for index in label_indices:
                ax.annotate(
                    panel.iloc[index]["gene"],
                    coordinates[index],
                    xytext=(3, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color="#1f2937",
                )
            row_summary = next(
                item for item in summary_rows if item["series"] == series and item["fraction"] == fraction
            )
            subtitle = (
                f"{int(fraction * 100)}% UMIs · {row_summary['n_cells']:,} cells"
                if series == "UMI"
                else f"{int(fraction * 100)}% cells · {row_summary['n_cells']:,} cells"
            )
            ax.set_title(subtitle, fontsize=11, pad=8)
            ax.set_xlim(x_min - x_pad, x_max + x_pad)
            ax.set_ylim(y_min - y_pad, y_max + y_pad)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#d1d5db")
                spine.set_linewidth(0.8)
        axes[row, 0].set_ylabel(
            "Molecular-depth scaling" if series == "UMI" else "Cell-number scaling",
            fontsize=11,
            labelpad=12,
        )

    handles = [
        Line2D([0], [0], marker="o", linestyle="", markersize=7, color=PALETTE[module - 1], label=f"Module {module}")
        for module in range(1, n_modules + 1)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=n_modules, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("16-hour CD4 T-cell gene covariance embeddings", fontsize=17, y=0.985)
    fig.text(
        0.5,
        0.945,
        "160 fixed genes · spectral embeddings aligned to the 100% reference · colors fixed by reference covariance modules",
        ha="center",
        fontsize=10,
        color="#4b5563",
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.89, bottom=0.09, wspace=0.05, hspace=0.15)
    figure_path = OUTPUT / "tcell_16h_gene_embedding_umi_cells_2x4.png"
    fig.savefig(figure_path, dpi=220, facecolor="white")
    fig.savefig(OUTPUT / "tcell_16h_gene_embedding_umi_cells_2x4.pdf", facecolor="white")
    plt.close(fig)

    for (series, fraction), coordinates in embeddings.items():
        panel[f"{series.lower()}_{int(fraction * 100):03d}_x"] = coordinates[:, 0]
        panel[f"{series.lower()}_{int(fraction * 100):03d}_y"] = coordinates[:, 1]
    panel.to_csv(OUTPUT / "gene_panel_and_embeddings.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTPUT / "embedding_sampling_summary.csv", index=False)
    print(f"counts={counts.shape}, nnz={counts.nnz:,}")
    print(f"saved {figure_path}")
    print(panel.groupby("module").size().to_string())


if __name__ == "__main__":
    main()
