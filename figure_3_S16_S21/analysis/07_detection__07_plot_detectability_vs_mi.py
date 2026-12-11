#!/usr/bin/env python3
"""Plot pathway discoverability against fitted global RNA information."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pathway_label(value: str) -> str:
    return value.removeprefix("HALLMARK_").replace("_", " ").title()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detectability", required=True, nargs="+")
    parser.add_argument("--mi-points", required=True)
    parser.add_argument("--mi-curve", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--output-prefix",
        default="07_pathway_discoverability_vs_global_mi",
    )
    args = parser.parse_args()

    frames = []
    for path in args.detectability:
        frame = pd.read_csv(path)
        frame["sampling_run"] = Path(path).parents[1].name
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data = data.loc[data["reference_detected"]].copy()
    duplicate_depths = data[["sampling_run", "fraction"]].drop_duplicates()["fraction"].duplicated()
    if duplicate_depths.any():
        raise ValueError("Input runs contain overlapping thinning fractions")

    reference_contrasts = (
        data[
            [
                "pathway",
                "target_id",
                "lineage",
                "stage",
                "baseline_stage",
                "reference_NES",
                "reference_padj",
            ]
        ]
        .drop_duplicates()
        .assign(abs_reference_NES=lambda frame: frame["reference_NES"].abs())
        .sort_values(
            ["pathway", "abs_reference_NES", "reference_padj", "target_id"],
            ascending=[True, False, True, True],
        )
        .groupby("pathway", as_index=False)
        .head(1)
    )
    pooled = data.merge(
        reference_contrasts[["pathway", "target_id"]],
        on=["pathway", "target_id"],
        how="inner",
        validate="many_to_one",
    )

    # The global-information analysis used its own HVG-specific UMI definition.
    # Match analyses by thinning fraction, interpolate the corresponding median
    # HVG depth, and then evaluate the already fitted global-information curve.
    mi_points = pd.read_csv(args.mi_points)
    fraction_depth = (
        mi_points.groupby("fraction_of_query_pool", as_index=False)["median_hvg_umi"]
        .median()
        .sort_values("fraction_of_query_pool")
    )
    mi_curve = pd.read_csv(args.mi_curve).sort_values("U")

    pooled["median_hvg_umi"] = np.interp(
        pooled["fraction"],
        fraction_depth["fraction_of_query_pool"],
        fraction_depth["median_hvg_umi"],
    )
    pooled["global_mi_fitted"] = np.interp(
        pooled["median_hvg_umi"], mi_curve["U"], mi_curve["I_fitted"]
    )

    full_fraction = 1.0
    full_hvg_umi = float(
        np.interp(
            full_fraction,
            fraction_depth["fraction_of_query_pool"],
            fraction_depth["median_hvg_umi"],
        )
    )
    full_mi = float(np.interp(full_hvg_umi, mi_curve["U"], mi_curve["I_fitted"]))
    endpoint = (
        pooled.sort_values("fraction").groupby("pathway", as_index=False).tail(1).copy()
    )
    endpoint["fraction"] = full_fraction
    endpoint["median_hvg_umi"] = full_hvg_umi
    endpoint["global_mi_fitted"] = full_mi
    endpoint["detection_probability"] = 1.0
    pooled = pd.concat([pooled, endpoint], ignore_index=True)

    pathways = (
        pooled.groupby("pathway")["detection_probability"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    ncols = 4
    nrows = (len(pathways) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(13.5, 17.5), sharex=True, sharey=True
    )
    axes = np.asarray(axes).ravel()

    blue = "#2864A8"
    gold = "#B7791F"
    grid = "#D9DEE7"
    ink = "#20242B"

    for index, pathway in enumerate(pathways):
        ax = axes[index]
        frame = pooled.loc[pooled["pathway"].eq(pathway)].sort_values(
            "global_mi_fitted"
        )
        ax.plot(
            frame["global_mi_fitted"],
            frame["detection_probability"],
            color=blue,
            linewidth=1.8,
            marker="o",
            markersize=3.8,
            markerfacecolor="white",
            markeredgewidth=1.2,
        )
        ax.scatter(
            [full_mi],
            [1.0],
            s=18,
            color=gold,
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
        )
        ax.axhline(
            0.5, color="#7B818A", linewidth=0.8, linestyle=(0, (3, 3)), zorder=0
        )
        ax.set_xlim(0, 11.3)
        ax.set_ylim(-0.04, 1.04)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(axis="y", color=grid, linewidth=0.65)
        ax.set_title(
            f"{pathway_label(pathway)}\n"
            f"{frame['lineage'].iloc[0]}: {frame['stage'].iloc[0]} vs "
            f"{frame['baseline_stage'].iloc[0]}  "
            f"(reference NES = {frame['reference_NES'].iloc[0]:.2f})",
            fontsize=8.5,
            color=ink,
            loc="left",
            pad=5,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#AEB5BF")
        ax.tick_params(labelsize=8, colors="#555B64", length=2.5)

    for ax in axes[len(pathways) :]:
        ax.set_visible(False)

    fig.suptitle(
        "Pathway discoverability over global RNA information",
        x=0.07,
        y=0.992,
        ha="left",
        fontsize=17,
        color=ink,
    )
    fig.text(
        0.07,
        0.973,
        "One contrast per pathway: largest |NES| significant full-reference contrast; 20 replicates at each of 20 sampled MI levels; gold is the full reference",
        ha="left",
        fontsize=9.5,
        color="#555B64",
    )
    fig.supxlabel("Fitted global RNA information (nats)", y=0.012, fontsize=11, color=ink)
    fig.supylabel("Detection probability", x=0.018, fontsize=11, color=ink)
    fig.tight_layout(rect=(0.04, 0.025, 0.995, 0.955), h_pad=1.25, w_pad=0.8)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mapped = output_dir / f"{args.output_prefix}.csv"
    png = output_dir / f"{args.output_prefix}.png"
    pdf = output_dir / f"{args.output_prefix}.pdf"
    pooled.sort_values(["pathway", "fraction"]).to_csv(mapped, index=False)
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    print(f"full reference: median HVG UMI={full_hvg_umi:.1f}, fitted MI={full_mi:.3f} nats")
    print(f"wrote {mapped}")
    print(f"wrote {png}")
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
