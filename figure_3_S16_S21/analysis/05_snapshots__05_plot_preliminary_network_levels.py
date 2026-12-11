#!/usr/bin/env python3
"""Panel F: reproduce the preliminary 16 h T-cell correlation-network snapshots.

The four panels intentionally preserve the preliminary visualization contract:
100 frozen genes and modules, one full-depth layout, and all correlations passing
the same absolute threshold. Only molecular depth changes between panels.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse


LAB_ROOT = Path("/n/holylabs/rongma_lab/Lab/scaling_law")
LOCAL_ROOT = Path("/Users/jh/Projects/scaling_law")
ROOT = LAB_ROOT if LAB_ROOT.exists() else LOCAL_ROOT
MAIN_FIGURE = ROOT / "jingyuan/figure3_final_audit/02_mi_level_task_grid"
GENE_EMBEDDING = ROOT / "jingyuan/tcell_gene_embedding"
OUTPUT = MAIN_FIGURE / "results/05_coexpression_network"
SELECTED_DEPTHS = (
    MAIN_FIGURE
    / "results/01_clustering/01B_information_selected_depths.csv"
)
PRIOR_PANEL = (
    GENE_EMBEDDING
    / "connectivity_phase_transition/tcell_16h_connectivity_gene_panel.csv"
)

sys.path.insert(0, str(GENE_EMBEDDING))
import generate_tcell_gene_embeddings as tcell_embedding  # noqa: E402

tcell_embedding.INPUT = GENE_EMBEDDING / "input"
load_selected_counts = tcell_embedding.load_selected_counts


THRESHOLD = 0.20  # Saved main-figure edge rule (05F_config.json).
LAYOUT_SEED = 20260718
NETWORK_FIGSIZE = (4.25, 4.25)
DPI = 600
NODE_SIZE = 34
POSITIVE_EDGE_WIDTH = 0.55
NEGATIVE_EDGE_WIDTH = 0.65
POSITIVE_EDGE_ALPHA = 0.22
NEGATIVE_EDGE_ALPHA = 0.35

PALETTE = {
    1: "#2563eb",
    2: "#7c3aed",
    3: "#d4a72c",
    4: "#0891b2",
}
MODULE_NAMES = {
    1: "Cytotoxic effector",
    2: "Activation / differentiation",
    3: "CCR7 / interferon",
    4: "Growth / metabolism",
}
POSITIVE_EDGE_COLOR = "#2e8b57"
NEGATIVE_EDGE_COLOR = "#d1495b"


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if np.isclose(fraction, 1.0):
        return counts.copy()
    rng = np.random.default_rng(seed)
    result = counts.copy()
    result.data = rng.binomial(result.data.astype(np.int32), fraction).astype(np.float32)
    result.eliminate_zeros()
    return result


def standardized_correlation(counts: sparse.csr_matrix, indices: np.ndarray) -> np.ndarray:
    panel = counts[:, indices].toarray().astype(float)
    totals = panel.sum(axis=1)
    nonzero = totals > 0
    panel[nonzero] *= (10_000.0 / totals[nonzero])[:, None]
    panel = np.log1p(panel)
    panel -= panel.mean(axis=0)
    scale = panel.std(axis=0)
    scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
    panel /= scale
    correlation = np.cov(panel, rowvar=False, ddof=1)
    correlation[~np.isfinite(correlation)] = 0.0
    correlation = np.clip(correlation, -1.0, 1.0)
    np.fill_diagonal(correlation, 0.0)
    return correlation


def threshold_graph(correlation: np.ndarray) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(range(correlation.shape[0]))
    row, column = np.triu_indices(correlation.shape[0], k=1)
    keep = np.abs(correlation[row, column]) >= THRESHOLD
    for source, target, value in zip(
        row[keep], column[keep], correlation[row[keep], column[keep]]
    ):
        graph.add_edge(
            int(source),
            int(target),
            weight=float(abs(value)),
            correlation=float(value),
        )
    return graph


def preliminary_layout(panel: pd.DataFrame, full_correlation: np.ndarray) -> dict[int, np.ndarray]:
    backbone = nx.Graph()
    backbone.add_nodes_from(range(len(panel)))
    absolute = np.abs(full_correlation)
    for row in range(len(panel)):
        strongest = np.argpartition(absolute[row], -2)[-2:]
        for column in strongest:
            if row != column:
                backbone.add_edge(
                    int(row), int(column), weight=float(absolute[row, column])
                )
    initial = {
        row: np.array([panel.iloc[row]["full_x"], panel.iloc[row]["full_y"]], dtype=float)
        for row in range(len(panel))
    }
    return nx.spring_layout(
        backbone,
        pos=initial,
        weight="weight",
        seed=LAYOUT_SEED,
        iterations=600,
        k=0.24,
    )


def draw_network(
    axis: plt.Axes,
    graph: nx.Graph,
    positions: dict[int, np.ndarray],
    modules: np.ndarray,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
) -> None:
    positive = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data["correlation"] >= 0
    ]
    negative = [
        (source, target)
        for source, target, data in graph.edges(data=True)
        if data["correlation"] < 0
    ]
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=positive,
        width=POSITIVE_EDGE_WIDTH,
        edge_color=POSITIVE_EDGE_COLOR,
        alpha=POSITIVE_EDGE_ALPHA,
        ax=axis,
    )
    nx.draw_networkx_edges(
        graph,
        positions,
        edgelist=negative,
        width=NEGATIVE_EDGE_WIDTH,
        edge_color=NEGATIVE_EDGE_COLOR,
        style="solid",
        alpha=NEGATIVE_EDGE_ALPHA,
        ax=axis,
    )
    for module in sorted(PALETTE):
        nodes = np.flatnonzero(modules == module).tolist()
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=nodes,
            node_size=NODE_SIZE,
            node_color=PALETTE[module],
            edgecolors="white",
            linewidths=0.35,
            alpha=0.94,
            ax=axis,
        )
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_aspect("equal")
    axis.set_axis_off()


def save_legends() -> None:
    # A thin, tall legend: one vertical label per module, with its marker above.
    figure, axis = plt.subplots(figsize=(1.35, 2.45))
    x_positions = np.linspace(0.12, 0.88, len(MODULE_NAMES))
    for x_position, module in zip(x_positions, sorted(MODULE_NAMES)):
        axis.scatter(
            x_position,
            0.95,
            s=38,
            color=PALETTE[module],
            edgecolors="white",
            linewidths=0.35,
            clip_on=False,
        )
        axis.text(
            x_position,
            0.90,
            MODULE_NAMES[module],
            rotation=270,
            rotation_mode="anchor",
            ha="left",
            va="center",
            fontsize=8,
            color="#111827",
        )
    axis.set_xlim(0, 1)
    axis.set_ylim(0.24, 1)
    axis.set_axis_off()
    figure.savefig(
        OUTPUT / "05F_node_legend.png",
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    figure.savefig(
        OUTPUT / "05F_node_legend.pdf",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(figure)

    edge_handles = [
        Line2D([0], [0], color=POSITIVE_EDGE_COLOR, linewidth=1.4,
               linestyle="-", label="Positive correlation"),
        Line2D([0], [0], color=NEGATIVE_EDGE_COLOR, linewidth=1.4,
               linestyle="-", label="Negative correlation"),
    ]
    figure, axis = plt.subplots(figsize=(2.65, 0.72))
    axis.legend(
        handles=edge_handles,
        loc="center",
        frameon=False,
        ncol=1,
        fontsize=8,
        handlelength=2.0,
        handletextpad=0.55,
        labelspacing=0.28,
        borderaxespad=0,
    )
    axis.set_axis_off()
    figure.savefig(
        OUTPUT / "05F_edge_legend.png",
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    figure.savefig(
        OUTPUT / "05F_edge_legend.pdf",
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts, cells, all_genes = load_selected_counts()
    panel = pd.read_csv(PRIOR_PANEL)
    depths = pd.read_csv(SELECTED_DEPTHS).sort_values("level_index")
    expected_information = (0.15, 0.50, 0.80, 1.00)
    observed_information = tuple(
        np.round(depths["target_information_fraction_of_full_depth"], 2)
    )
    if observed_information != expected_information:
        raise ValueError(f"Unexpected information levels: {observed_information}")

    gene_lookup = {gene: index for index, gene in enumerate(all_genes.astype(str))}
    missing = sorted(set(panel["gene"].astype(str)) - set(gene_lookup))
    if missing:
        raise ValueError(f"Preliminary panel genes missing from 16 h matrix: {missing}")
    indices = np.asarray([gene_lookup[gene] for gene in panel["gene"].astype(str)], dtype=int)
    modules = panel["module"].astype(int).to_numpy()

    full_correlation = standardized_correlation(counts, indices)
    positions = preliminary_layout(panel, full_correlation)
    position_array = np.vstack([positions[index] for index in range(len(panel))])
    x_padding = 0.06 * np.ptp(position_array[:, 0])
    y_padding = 0.06 * np.ptp(position_array[:, 1])
    x_limits = (
        float(position_array[:, 0].min() - x_padding),
        float(position_array[:, 0].max() + x_padding),
    )
    y_limits = (
        float(position_array[:, 1].min() - y_padding),
        float(position_array[:, 1].max() + y_padding),
    )

    node_table = panel[["gene", "module"]].copy()
    node_table["module_name"] = node_table["module"].map(MODULE_NAMES)
    node_table["network_x"] = position_array[:, 0]
    node_table["network_y"] = position_array[:, 1]
    node_table.to_csv(OUTPUT / "05F_network_nodes.csv", index=False)

    summaries = []
    edge_tables = []
    for row in depths.itertuples(index=False):
        fraction = float(row.target_information_fraction_of_full_depth)
        sampling_rate = float(row.sampling_rate_of_query_pool)
        sampled = thin_counts(counts, sampling_rate, int(row.seed))
        correlation = standardized_correlation(sampled, indices)
        graph = threshold_graph(correlation)
        tag = f"f{int(round(100 * fraction)):03d}"

        figure = plt.figure(figsize=NETWORK_FIGSIZE)
        axis = figure.add_axes([0.005, 0.005, 0.99, 0.99])
        draw_network(axis, graph, positions, modules, x_limits, y_limits)
        figure.savefig(OUTPUT / f"05F_network_{tag}.png", dpi=DPI, facecolor="white")
        figure.savefig(OUTPUT / f"05F_network_{tag}.pdf", facecolor="white")
        plt.close(figure)

        totals = np.asarray(sampled[:, indices].sum(axis=1)).ravel()
        components = list(nx.connected_components(graph))
        largest = max((len(component) for component in components), default=0)
        summaries.append(
            {
                "level_index": int(row.level_index),
                "information_fraction": fraction,
                "sampling_rate": sampling_rate,
                "median_100_gene_umi": float(np.median(totals)),
                "n_cells": int(sampled.shape[0]),
                "n_edges": int(graph.number_of_edges()),
                "largest_component_nodes": int(largest),
                "connected_nodes": int(sum(degree > 0 for _, degree in graph.degree())),
            }
        )
        for source, target, data in graph.edges(data=True):
            edge_tables.append(
                {
                    "information_fraction": fraction,
                    "source_gene": panel.iloc[source]["gene"],
                    "target_gene": panel.iloc[target]["gene"],
                    "correlation": data["correlation"],
                }
            )

    pd.DataFrame(summaries).to_csv(OUTPUT / "05F_network_summary.csv", index=False)
    pd.DataFrame(edge_tables).to_csv(OUTPUT / "05F_network_edges.csv.gz", index=False)
    save_legends()

    config = {
        "panel": "F",
        "preliminary_plot_reproduced": "tcell_16h_umi_connectivity_network_snapshots",
        "cells": "10,000 balanced 16 h cells: 2,500 each TN, TCM, TEM, TEMRA",
        "n_cells": int(len(cells)),
        "n_genes": int(len(panel)),
        "normalization": "log1p CP10K within the fixed 100-gene panel, then gene z-score",
        "edge_rule": f"absolute Pearson correlation >= {THRESHOLD}",
        "edge_encoding": "positive and negative correlations are both solid; sign is encoded by color",
        "layout": "two-neighbor full-depth correlation backbone initialized from preliminary spectral coordinates; frozen across depths",
        "information_fractions": list(expected_information),
        "sampling_rates": depths["sampling_rate_of_query_pool"].tolist(),
        "seeds": depths["seed"].astype(int).tolist(),
    }
    (OUTPUT / "05F_config.json").write_text(json.dumps(config, indent=2) + "\n")

    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
