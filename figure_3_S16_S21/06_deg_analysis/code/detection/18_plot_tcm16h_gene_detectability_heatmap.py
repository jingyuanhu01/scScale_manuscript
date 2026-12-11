#!/usr/bin/env python3
"""Plot gene-level detectability across MI for TCM 16 h versus 0 h."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
INPUT = (
    PROJECT
    / "jingyuan/tcell_pathway_pilot/outputs/16_limma_voom_linear_mi_deg_discoverability"
    / "summary/16_gene_detection_probabilities.csv.gz"
)
OUTPUT_DIR = (
    PROJECT / "jingyuan/tcell_pathway_pilot/outputs/18_gene_detectability_heatmap"
)
TARGET = "TCM_16h_vs_0h"
UP_COLOR = "#C94F37"
DOWN_COLOR = "#2D6FA3"
INK = "#222222"
GRID = "#D8D8D8"


def cell_edges(centers: np.ndarray) -> np.ndarray:
    """Return cell edges for monotonically increasing cell centers."""
    mids = (centers[:-1] + centers[1:]) / 2
    return np.r_[centers[0] - (mids[0] - centers[0]), mids, centers[-1] + (centers[-1] - mids[-1])]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(INPUT)
    data = data.loc[data["target_id"].eq(TARGET)].copy()
    if data.empty:
        raise ValueError(f"No rows found for {TARGET}")

    mi_levels = np.sort(data["target_global_mi"].unique())
    i_star = float(mi_levels[-1])
    mi_ratio = mi_levels / i_star

    probability = data.pivot(
        index="gene", columns="target_global_mi", values="detection_probability"
    ).reindex(columns=mi_levels)
    gene_info = (
        data.drop_duplicates("gene")
        .set_index("gene")[["reference_logFC", "reference_FDR", "reference_t"]]
        .reindex(probability.index)
    )

    reached_50 = probability.ge(0.5)
    first_50_col = reached_50.to_numpy().argmax(axis=1)
    first_50 = pd.Series(mi_levels[first_50_col], index=probability.index, name="i50")
    first_50.loc[~reached_50.any(axis=1)] = np.inf
    mean_probability = probability.mean(axis=1).rename("mean_detection_probability")

    ordering = gene_info.join(first_50).join(mean_probability)
    ordering["direction"] = np.where(ordering["reference_logFC"] > 0, "Up", "Down")
    ordering = ordering.sort_values(
        ["direction", "i50", "mean_detection_probability", "reference_t"],
        ascending=[False, True, False, False],
    )
    up_genes = ordering.index[ordering["direction"].eq("Up")].tolist()
    down_genes = ordering.index[ordering["direction"].eq("Down")].tolist()
    ordered_genes = up_genes + down_genes
    ordering = ordering.loc[ordered_genes]

    signs = np.sign(ordering["reference_logFC"].to_numpy())[:, None]
    signed_probability = probability.loc[ordered_genes].to_numpy() * signs
    mean_detected = probability.sum(axis=0).to_numpy()

    plot_table = (
        data.merge(ordering.reset_index()[["gene", "i50", "direction"]], on="gene")
        .assign(
            information_in_i_star=lambda x: x["target_global_mi"] / i_star,
            signed_detection_probability=lambda x: np.sign(x["reference_logFC"])
            * x["detection_probability"],
        )
        .sort_values(["direction", "i50", "gene", "target_global_mi"], ascending=[False, True, True, True])
    )
    plot_table.to_csv(
        OUTPUT_DIR / "18_tcm16h_gene_detectability_heatmap_data.csv.gz",
        index=False,
        compression="gzip",
    )

    cmap = LinearSegmentedColormap.from_list(
        "signed_detectability", [DOWN_COLOR, "#F7F7F5", UP_COLOR], N=256
    )
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(8.2, 7.1))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 0.035],
        height_ratios=[5.2, 1.05],
        hspace=0.08,
        wspace=0.06,
    )
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_curve = fig.add_subplot(gs[1, 0], sharex=ax_heat)
    ax_cbar = fig.add_subplot(gs[0, 1])

    x_edges = cell_edges(mi_ratio)
    y_edges = np.arange(len(ordered_genes) + 1)
    mesh = ax_heat.pcolormesh(
        x_edges,
        y_edges,
        signed_probability,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        shading="flat",
        rasterized=True,
    )
    ax_heat.invert_yaxis()
    ax_heat.axhline(len(up_genes), color=INK, linewidth=0.8)
    reference_boundary = (mi_ratio[-2] + mi_ratio[-1]) / 2
    ax_heat.axvline(reference_boundary, color=INK, linewidth=1.1)
    ax_heat.set_yticks([len(up_genes) / 2, len(up_genes) + len(down_genes) / 2])
    ax_heat.set_yticklabels(
        [f"Upregulated\n({len(up_genes):,})", f"Downregulated\n({len(down_genes):,})"]
    )
    ax_heat.tick_params(axis="y", length=0, pad=8)
    ax_heat.tick_params(axis="x", bottom=False, labelbottom=False)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)

    ax_heat.set_title(
        "Gene-level detectability across RNA information",
        loc="left",
        fontsize=16,
        fontweight="semibold",
        color=INK,
        pad=25,
    )
    ax_heat.text(
        0,
        1.015,
        "TCM, 16 h versus 0 h  ·  4,573 full-depth reference DEGs  ·  20 thinning replicates",
        transform=ax_heat.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        color="#555555",
    )
    cbar = fig.colorbar(mesh, cax=ax_cbar)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.set_ticklabels(["1", "0.5", "0", "0.5", "1"])
    cbar.set_label("Detection probability", rotation=90, labelpad=11)
    cbar.ax.text(0.5, 1.02, "Up", transform=cbar.ax.transAxes, ha="center", va="bottom", color=UP_COLOR, fontsize=9)
    cbar.ax.text(0.5, -0.02, "Down", transform=cbar.ax.transAxes, ha="center", va="top", color=DOWN_COLOR, fontsize=9)
    cbar.outline.set_visible(False)

    ax_curve.plot(mi_ratio[:-1], mean_detected[:-1], color=INK, linewidth=2.2, zorder=3)
    ax_curve.scatter(mi_ratio[:-1], mean_detected[:-1], color=INK, s=17, zorder=4)
    ax_curve.plot(mi_ratio[-2:], mean_detected[-2:], color=INK, linewidth=1.3, linestyle=(0, (3, 2)), zorder=2)
    ax_curve.scatter([mi_ratio[-1]], [mean_detected[-1]], facecolor="white", edgecolor=INK, linewidth=1.3, s=31, zorder=5)
    ax_curve.axvline(reference_boundary, color=INK, linewidth=1.1)
    ax_curve.set_ylabel("DEGs\nrediscovered", fontsize=10.5)
    ax_curve.set_xlabel("Global RNA information")
    ax_curve.set_ylim(0, len(ordered_genes) * 1.05)
    ax_curve.set_yticks([0, 2000, 4000])
    ax_curve.grid(axis="y", color=GRID, linewidth=0.7)
    ax_curve.spines["top"].set_visible(False)
    ax_curve.spines["right"].set_visible(False)
    ax_curve.spines["left"].set_color(INK)
    ax_curve.spines["bottom"].set_color(INK)
    ax_curve.set_xticks([0.25, 0.5, 0.75, 1.0])
    ax_curve.set_xticklabels(
        [r"$0.25I^*$", r"$0.5I^*$", r"$0.75I^*$", "$I^*$\n(reference)"]
    )
    ax_curve.set_xlim(x_edges[0], x_edges[-1])

    ax_blank = fig.add_subplot(gs[1, 1])
    ax_blank.axis("off")
    fig.subplots_adjust(left=0.18, right=0.92, top=0.88, bottom=0.11)

    for extension in ("png", "pdf"):
        fig.savefig(
            OUTPUT_DIR / f"18_tcm16h_gene_detectability_heatmap.{extension}",
            dpi=350,
            bbox_inches="tight",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
