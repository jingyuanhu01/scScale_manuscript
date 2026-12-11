#!/usr/bin/env python3
"""19: Fixed reference-ranked marker-gene heatmaps in held-out molecules."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
import pandas as pd
from scipy import sparse

from pipeline_config import OUTPUTS


INPUT = OUTPUTS / "03_testing_matrix"
HVG_INPUT = OUTPUTS / "05_scscale_hvg_matrix"
RECOVERY_INPUT = OUTPUTS / "16_deg_marker_recovery"
OUTPUT = OUTPUTS / "19_heldout_top_marker_heatmap_grid"
INDIVIDUAL = OUTPUT / "individual_panels"

RATES = (0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
         0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00)
CELL_TYPES = ("TN", "TCM", "TEM", "TEMRA", "nTreg", "Other")
COLORS = ("#2453D4", "#2F9E61", "#E87521", "#C43C39", "#7851A9", "#6B7280")
N_MARKERS_PER_TYPE = 20
REFERENCE_PROBABILITY = 0.5
SEED = 20260819
MIN_CELLS_PER_STRATUM = 3

INK = "#111827"
MUTED = "#64748B"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_open_orange", ["#2453D4", "#DCE7FA", "#FFFFFF", "#F8DDC7", "#E87521"]
)


def collapse_cell_type(value: str) -> str:
    for label in ("TEMRA", "TEM", "TCM", "TN", "nTreg"):
        if str(value).startswith(label):
            return label
    return "Other"


def thin_counts(counts: sparse.csr_matrix, fraction: float, seed: int) -> sparse.csr_matrix:
    if fraction == 1:
        return counts.copy()
    rng = np.random.default_rng(seed)
    result = counts.copy()
    result.data = rng.binomial(result.data, fraction).astype(np.int32)
    result.eliminate_zeros()
    return result


def balanced_expression(
    counts: sparse.csr_matrix, metadata: pd.DataFrame, gene_indices: np.ndarray
) -> np.ndarray:
    """Gene x cell-type log2(CPM+1), conditions within donor then donors equally."""
    labels = metadata["Cell_population"].astype(str).map(collapse_cell_type).to_numpy()
    donors = metadata["Donor"].astype(str).to_numpy()
    conditions = metadata["condition"].astype(str).to_numpy()
    total_umi = np.asarray(counts.sum(axis=1)).ravel()
    result = np.empty((len(gene_indices), len(CELL_TYPES)), dtype=float)

    for type_index, cell_type in enumerate(CELL_TYPES):
        donor_values = []
        for donor in np.unique(donors):
            condition_values = []
            for condition in np.unique(conditions):
                selected = (
                    (labels == cell_type) & (donors == donor) & (conditions == condition)
                )
                if np.count_nonzero(selected) < MIN_CELLS_PER_STRATUM:
                    continue
                library = float(total_umi[selected].sum())
                if library <= 0:
                    raise ValueError("A held-out pseudobulk has zero molecules")
                values = np.asarray(counts[selected][:, gene_indices].sum(axis=0)).ravel()
                condition_values.append(np.log2(1.0 + 1_000_000.0 * values / library))
            if condition_values:
                donor_values.append(np.mean(condition_values, axis=0))
        if len(donor_values) != 3:
            raise ValueError(f"Expression for {cell_type} does not include all donors")
        result[:, type_index] = np.mean(donor_values, axis=0)
    return result


def draw_heatmap(axis: plt.Axes, matrix: np.ndarray, limit: float, title: str,
                 show_blocks: bool) -> plt.AxesImage:
    image = axis.imshow(matrix, cmap=DIVERGING, vmin=-limit, vmax=limit, aspect="auto")
    axis.set_title(title, fontsize=10.2, fontweight="bold", color=INK, pad=7)
    axis.set_xticks(np.arange(len(CELL_TYPES)), CELL_TYPES, rotation=45,
                    ha="right", fontsize=7.3)
    midpoints = np.arange(len(CELL_TYPES)) * N_MARKERS_PER_TYPE + (N_MARKERS_PER_TYPE - 1) / 2
    axis.set_yticks(midpoints)
    axis.set_yticklabels(
        [f"{label} markers" for label in CELL_TYPES] if show_blocks else [], fontsize=7.5
    )
    axis.tick_params(axis="x", length=0, pad=3)
    axis.tick_params(axis="y", length=0, pad=14)
    for boundary in np.arange(N_MARKERS_PER_TYPE - 0.5, len(matrix), N_MARKERS_PER_TYPE):
        axis.axhline(boundary, color="white", linewidth=1.2)
    # Outline the expected marker block for each matching cell-type column.
    for index in range(len(CELL_TYPES)):
        axis.add_patch(plt.Rectangle(
            (index - 0.5, index * N_MARKERS_PER_TYPE - 0.5),
            1, N_MARKERS_PER_TYPE, fill=False, edgecolor=INK,
            linewidth=0.75, alpha=0.65,
        ))
    for spine in axis.spines.values():
        spine.set_visible(False)
    return image


def add_marker_strip(figure: plt.Figure, axis: plt.Axes) -> None:
    position = axis.get_position()
    strip = figure.add_axes([position.x0 - 0.010, position.y0, 0.005, position.height])
    values = np.repeat(np.arange(len(CELL_TYPES)), N_MARKERS_PER_TYPE)[:, None]
    strip.imshow(values, cmap=ListedColormap(COLORS), vmin=0, vmax=len(CELL_TYPES) - 1,
                 aspect="auto", interpolation="nearest")
    strip.axis("off")


def plot_grid(matrices: list[np.ndarray], depths: list[float], limit: float) -> None:
    figure, axes = plt.subplots(4, 4, figsize=(13.8, 14.2))
    image = None
    for index, (matrix, rate, depth) in enumerate(zip(matrices, RATES, depths)):
        row, column = divmod(index, 4)
        axis = axes[row, column]
        image = draw_heatmap(
            axis, matrix, limit, f"{depth:g} median UMI  ·  {rate:g}×", column == 0
        )
    for index in range(len(matrices), 16):
        axes.flat[index].axis("off")
    if image is None:
        raise ValueError("No held-out heatmaps were generated")
    colorbar = figure.colorbar(image, ax=axes, fraction=0.018, pad=0.025,
                              shrink=0.80, extend="both")
    colorbar.set_label("Held-out expression\n(full-depth gene z-score scale)", fontsize=9)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(labelsize=8)
    figure.suptitle(
        "Reference-defined marker genes in held-out molecules", x=0.055, y=0.985,
        ha="left", va="top", fontsize=18, fontweight="bold", color=INK,
    )
    figure.text(
        0.055, 0.958,
        "20 markers per cell type · fixed reference rank and column order · held-out query expression only",
        ha="left", va="top", fontsize=9.4, color=MUTED,
    )
    figure.text(
        0.055, 0.938,
        "Rows are genes (names suppressed); colored strips identify marker blocks and outlines show matched blocks",
        ha="left", va="top", fontsize=8.6, color=MUTED,
    )
    figure.subplots_adjust(left=0.115, right=0.89, bottom=0.055, top=0.90,
                           wspace=0.30, hspace=0.34)
    for index in range(len(matrices)):
        add_marker_strip(figure, axes.flat[index])
    figure.savefig(OUTPUT / "19_heldout_top_marker_heatmap_grid.png", dpi=300, facecolor="white")
    figure.savefig(OUTPUT / "19_heldout_top_marker_heatmap_grid.pdf", facecolor="white")
    plt.close(figure)


def plot_individual(matrix: np.ndarray, rate: float, depth: float, limit: float) -> None:
    figure, axis = plt.subplots(figsize=(5.0, 6.2))
    image = draw_heatmap(axis, matrix, limit, f"{depth:g} median UMI  ·  {rate:g}×", True)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.05, pad=0.04, extend="both")
    colorbar.set_label("Held-out expression", fontsize=8.5)
    colorbar.outline.set_visible(False)
    figure.tight_layout()
    add_marker_strip(figure, axis)
    stem = f"19_rate_{rate:.3f}_median_umi_{depth:g}".replace(".", "p")
    figure.savefig(INDIVIDUAL / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(INDIVIDUAL / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    INDIVIDUAL.mkdir(parents=True, exist_ok=True)
    counts = sparse.load_npz(INPUT / "03_counts_all_genes.npz").tocsr()
    metadata = pd.read_csv(INPUT / "03_metadata.csv.gz", dtype={"cell_id": str})
    genes = pd.read_csv(INPUT / "03_genes.csv")
    hvg_table = pd.read_csv(HVG_INPUT / "05_genes.csv.gz")
    reference_markers = pd.read_csv(RECOVERY_INPUT / "16_reference_top100_markers.csv")
    expected_depth = pd.read_csv(RECOVERY_INPUT / "16_depth_summary.csv")
    if counts.shape != (len(metadata), len(genes)):
        raise ValueError("Count matrix dimensions do not match annotations")
    if list(hvg_table.columns) != ["gene"] or len(hvg_table) != 2_000:
        raise ValueError("Frozen-HVG annotation has an unexpected schema or length")

    # Resolve overlapping one-versus-rest lists without looking at held-out data:
    # a shared gene belongs to the reference cell type with the strongest effect.
    gene_owner = (
        reference_markers.sort_values(
            "reference_balanced_log2cpm_difference", ascending=False
        ).drop_duplicates("gene").set_index("gene")["Cell_type"]
    )
    owned = reference_markers[
        reference_markers.apply(
            lambda row: gene_owner.loc[row["gene"]] == row["Cell_type"], axis=1
        )
    ]
    selected = pd.concat([
        owned[owned["Cell_type"] == cell_type].sort_values("rank").head(
            N_MARKERS_PER_TYPE
        )
        for cell_type in CELL_TYPES
    ], ignore_index=True)
    if len(selected) != N_MARKERS_PER_TYPE * len(CELL_TYPES):
        raise ValueError("Reference marker table does not contain the requested fixed blocks")
    if selected["gene"].duplicated().any():
        raise ValueError("A gene occurs in more than one displayed marker block")

    gene_lookup = pd.Series(np.arange(len(genes)), index=genes["index"].astype(str))
    marker_indices = gene_lookup.loc[selected["gene"].astype(str)].to_numpy(dtype=int)
    hvg_indices = gene_lookup.loc[hvg_table["gene"].astype(str)].to_numpy(dtype=int)

    split_rng = np.random.default_rng(SEED + 16)
    reference = counts.copy()
    reference.data = split_rng.binomial(reference.data, REFERENCE_PROBABILITY).astype(np.int32)
    reference.eliminate_zeros()
    heldout_pool = (counts - reference).tocsr()
    heldout_pool.eliminate_zeros()

    balanced_values = []
    depths = []
    for rate_index, rate in enumerate(RATES):
        seed = SEED + 160_000 + 10_000 * rate_index + 1
        heldout = thin_counts(heldout_pool, rate, seed)
        balanced_values.append(balanced_expression(heldout, metadata, marker_indices))
        depths.append(float(np.median(
            np.asarray(heldout[:, hvg_indices].sum(axis=1)).ravel()
        )))
        print(f"rate={rate:g} median_HVG_UMI={depths[-1]:g}", flush=True)

    expected = expected_depth.set_index("sampling_rate_of_query_pool").loc[list(RATES)]
    if not np.array_equal(np.asarray(depths), expected["median_hvg_umi"].to_numpy()):
        raise ValueError("Reconstructed held-out depths differ from step 16")

    full_depth = balanced_values[-1]
    gene_mean = full_depth.mean(axis=1, keepdims=True)
    gene_sd = full_depth.std(axis=1, ddof=0, keepdims=True)
    if np.any(gene_sd == 0):
        raise ValueError("A displayed marker is constant across full-depth held-out cell types")
    matrices = [(values - gene_mean) / gene_sd for values in balanced_values]
    absolute_values = np.abs(np.concatenate([matrix.ravel() for matrix in matrices]))
    limit = float(np.ceil(np.quantile(absolute_values, 0.99) * 4) / 4)
    limit = max(limit, 2.0)

    rows = []
    for rate, depth, raw, matrix in zip(RATES, depths, balanced_values, matrices):
        for gene_index, marker in selected.iterrows():
            for type_index, cell_type in enumerate(CELL_TYPES):
                rows.append({
                    "sampling_rate_of_heldout_pool": rate,
                    "median_hvg_umi": depth,
                    "marker_cell_type": marker["Cell_type"],
                    "reference_rank": int(marker["rank"]),
                    "gene": marker["gene"],
                    "observed_cell_type": cell_type,
                    "heldout_balanced_log2_cpm_plus_1": float(raw[gene_index, type_index]),
                    "full_depth_calibrated_z": float(matrix[gene_index, type_index]),
                })
    values = pd.DataFrame(rows)
    values.to_csv(OUTPUT / "19_heldout_top_marker_expression.csv.gz", index=False)
    selected.to_csv(OUTPUT / "19_fixed_reference_marker_order.csv", index=False)

    plot_grid(matrices, depths, limit)
    for matrix, rate, depth in zip(matrices, RATES, depths):
        plot_individual(matrix, rate, depth, limit)

    expected_column = np.repeat(np.arange(len(CELL_TYPES)), N_MARKERS_PER_TYPE)
    top_column = np.array([np.argmax(matrix, axis=1) for matrix in matrices])
    correct_fraction = np.mean(top_column == expected_column[None, :], axis=1)
    manifest = {
        "analysis": "reference-defined marker-gene heatmaps in held-out molecules",
        "n_depths": len(RATES),
        "markers_per_cell_type": N_MARKERS_PER_TYPE,
        "n_displayed_genes": len(selected),
        "marker_selection_and_order": (
            "top reference-arm markers from step 16, with shared genes assigned to "
            "the cell type having the strongest reference effect; fixed across depth"
        ),
        "expression_source": "independent held-out/query molecules only",
        "expression": "donor- and condition-balanced log2(CPM+1)",
        "calibration": "each gene centered and scaled across cell types at full held-out depth",
        "shared_color_limit_99pct_rounded": limit,
        "fraction_values_color_clipped": float(np.mean(absolute_values > limit)),
        "fraction_markers_highest_in_expected_cell_type_by_depth": correct_fraction.tolist(),
    }
    (OUTPUT / "19_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
