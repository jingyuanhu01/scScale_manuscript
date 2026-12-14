#!/usr/bin/env python3
"""Draw the minimum-budget SLE design and post-hoc evaluation figure.

Panel A shows the post-reveal minimum-read planning sensitivity. Panels B--D
show the same design in a post-hoc biological evaluation. The plotting
functions and layout are unchanged from the original publication figure.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.interpolate import RectBivariateSpline

import make_sle_case_publication_figure as original


ROOT = Path(__file__).resolve().parents[2]
STEP5 = ROOT / "scinfodesign/outputs/143_sle_step5_disease_mi"
STEP9 = ROOT / "scinfodesign/outputs/181_sle_reads_aware_posthoc_evaluation"
PLANNING = ROOT / "scinfodesign/outputs/178b_sle_reads_aware_planning"
BRIDGE = (
    ROOT
    / "case2_sle_case_level_20260909T151030Z/case_level"
    / "partial_pooling_michaelis_menten_summary.json"
)
OUT = ROOT / "scinfodesign/outputs/183_sle_minimum_budget_publication_figure"

original.STEP9 = STEP9


INK = original.INK
MUTED = original.MUTED
SELECTED = original.SELECTED
GREEN = original.GREEN
PILOT = original.PILOT
GZMH = original.GZMH
GLOBAL = original.GLOBAL


def bridge_parameters() -> tuple[float, float]:
    summary = json.loads(BRIDGE.read_text())
    return (
        float(summary["u_infinity"]["case_estimate"]),
        float(summary["k_half_reads_per_cell"]["case_estimate"]),
    )


def reads_to_umi(reads: np.ndarray | float, u_infinity: float, k_half: float):
    reads = np.asarray(reads, dtype=float)
    return u_infinity * reads / (k_half + reads)


def umi_to_reads(umi: np.ndarray | float, u_infinity: float, k_half: float):
    umi = np.asarray(umi, dtype=float)
    return k_half * umi / (u_infinity - umi)


def load_optimum() -> dict[str, object]:
    payload = json.loads((PLANNING / "READS_AWARE_OPTIMUM.json").read_text())
    if payload["status"] not in {"PASS_READS_AWARE_PLANNING_SENSITIVITY", "PASS_RETROSPECTIVE_256_OPTIMIZATION"}:
        raise RuntimeError("planning output is not in PASS state")
    return payload


def draw_reads_landscape(ax: plt.Axes) -> None:
    payload = load_optimum()
    selected = payload["selected_design"]
    u_infinity, k_half = bridge_parameters()

    surface = pd.read_csv(STEP5 / "DISEASE_GLOBAL_LOCAL_RI_SURFACES.csv")
    global_df = surface[
        (surface["mode"] == "global")
        & (surface["count_scenario"] == "deterministic")
    ]
    local_df = surface[
        (surface["mode"] != "global")
        & (surface["count_scenario"] == "conservative_q10")
    ]
    s_grid = np.sort(global_df["S"].unique().astype(float))
    u_grid = np.sort(global_df["U"].unique().astype(float))

    def pivot(frame: pd.DataFrame) -> np.ndarray:
        return (
            frame.pivot(index="U", columns="S", values="RI_disease")
            .reindex(index=u_grid, columns=s_grid)
            .to_numpy(float)
        )

    global_ri = pivot(global_df)
    local_modes = sorted(local_df["mode"].unique())
    worst_local = np.nanmin(
        np.stack([pivot(local_df[local_df["mode"] == mode]) for mode in local_modes]),
        axis=0,
    )

    s_dense = np.linspace(s_grid.min(), s_grid.max(), 320)
    r_min = float(umi_to_reads(u_grid.min(), u_infinity, k_half))
    r_max = float(umi_to_reads(u_grid.max(), u_infinity, k_half))
    r_dense = np.linspace(r_min, r_max, 280)
    u_dense = reads_to_umi(r_dense, u_infinity, k_half)
    global_dense = RectBivariateSpline(u_grid, s_grid, global_ri, kx=2, ky=2, s=0)(
        u_dense, s_dense
    )
    local_dense = RectBivariateSpline(u_grid, s_grid, worst_local, kx=2, ky=2, s=0)(
        u_dense, s_dense
    )

    ss, rr = np.meshgrid(s_dense, r_dense)
    resource_million = ss * rr / 1e6
    ax.contour(
        s_dense,
        r_dense,
        resource_million,
        levels=[1, 2, 3, 4, 6, 10, 20, 40, 60],
        colors=["#B9C2CA"],
        linewidths=0.85,
        alpha=0.72,
    )
    feasible = ((global_dense >= 0.75) & (local_dense >= 0.60)).astype(float)
    ax.contourf(
        s_dense,
        r_dense,
        feasible,
        levels=[0.5, 1.5],
        colors=["#DDF3E7"],
        alpha=0.34,
    )
    global_constraint = "#6C4AA0"
    ax.contour(
        s_dense,
        r_dense,
        global_dense,
        levels=[0.75],
        colors=[global_constraint],
        linewidths=2.25,
    )
    ax.contour(
        s_dense,
        r_dense,
        local_dense,
        levels=[0.60],
        colors=[GZMH],
        linewidths=2.25,
    )

    pilot_rect = Rectangle(
        (100, r_min),
        350,
        r_max - r_min,
        facecolor=PILOT,
        edgecolor="#B87321",
        hatch="///",
        linewidth=1.0,
        alpha=0.35,
        zorder=4,
    )
    ax.add_patch(pilot_rect)

    selected_s = float(selected["S_cells_per_donor"])
    selected_r = float(selected["R_raw_GEX_read_pairs_per_cell"])
    selected_budget = selected_s * selected_r
    s_iso = np.linspace(max(100, selected_budget / r_max), 5000, 500)
    r_iso = selected_budget / s_iso
    keep = (r_iso >= r_min) & (r_iso <= r_max)
    ax.plot(
        s_iso[keep],
        r_iso[keep],
        color=GREEN,
        linewidth=1.75,
        linestyle="--",
        zorder=6,
    )

    historical = payload["status"] == "PASS_READS_AWARE_PLANNING_SENSITIVITY"
    if historical:
        translation = pd.read_csv(PLANNING / "READS_AWARE_DEPTH_TRANSLATION.csv")
        validated = translation[translation["design_id"] == "original_preregistered_validated"].iloc[0]
        validated_s = float(validated["S_cells_per_donor"])
        validated_r = float(validated["central_R_raw_GEX_read_pairs_per_cell"])

    ax.scatter(
        [selected_s],
        [selected_r],
        marker="*",
        s=230,
        color=SELECTED,
        edgecolor="white",
        linewidth=1.2,
        zorder=9,
    )
    if historical:
        ax.scatter([validated_s], [validated_r], marker="D", s=58, color=GLOBAL,
                   edgecolor="white", linewidth=0.9, zorder=8)

    ax.set_xlim(0, 5000)
    ax.set_ylim(max(400, r_min * 0.90), r_max * 1.02)
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax.set_yticks([500, 2500, 5000, 7500, 10000, 12500, 15000])
    ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Cells per donor")
    ax.set_ylabel("Raw GEX read pairs per cell")
    ax.set_title("SLE minimum-budget design", loc="left", pad=8)
    original.clean_ax(ax)

    handles = [
        Patch(
            facecolor=PILOT,
            edgecolor="#B87321",
            hatch="///",
            alpha=0.45,
            label="Frozen RMT pilot domain",
        ),
        Patch(
            facecolor="#DDF3E7",
            edgecolor="white",
            alpha=0.65,
            label="Feasible region",
        ),
        Line2D([0], [0], color=GZMH, lw=2.25, label="Local RI constraint"),
        Line2D([0], [0], color=global_constraint, lw=2.25, label="Global RI constraint"),
        Line2D([0], [0], color="#B9C2CA", lw=0.9, label="Equal-budget contours"),
        Line2D([0], [0], color=GREEN, lw=1.8, ls="--", label="Minimum-budget contour"),
        Line2D(
            [0],
            [0],
            marker="*",
            ms=11,
            color="none",
            markerfacecolor=SELECTED,
            markeredgecolor="white",
            label="Minimum-budget design",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            ms=6,
            color="none",
            markerfacecolor=GLOBAL,
            markeredgecolor="white",
            label="Original validated design",
        ),
    ]
    ax.legend(
        handles=handles if historical else handles[:-1],
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#D7DEE5",
        framealpha=0.95,
        ncol=2,
        borderpad=0.55,
        handlelength=2.3,
        fontsize=7.1,
    )


def relabel_new_design(ax_b: plt.Axes, biology_axes: list[plt.Axes]) -> None:
    ax_b.set_title("SLE-information retention", loc="left", pad=8)
    legend = ax_b.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            if text.get_text() == "Real optimal-design test":
                text.set_text("Observed: optimal design")
    biology_axes[1].set_title(
        "Optimal design", loc="center", y=1.02, pad=4, color=GLOBAL
    )
    for axis in ax_b.figure.axes:
        for text in axis.texts:
            if text.get_text() == "RMT design reproduces SLE biology":
                text.set_text("SLE biology retained")


def save_figure(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")


def export_source_data() -> None:
    surface = pd.read_csv(STEP5 / "DISEASE_GLOBAL_LOCAL_RI_SURFACES.csv")
    u_infinity, k_half = bridge_parameters()
    surface["central_R_raw_GEX_read_pairs_per_cell"] = umi_to_reads(
        surface["U"].to_numpy(float), u_infinity, k_half
    )
    surface.to_csv(OUT / "Figure_source_A_reads_landscape.csv", index=False)
    if (PLANNING / "READS_AWARE_DEPTH_TRANSLATION.csv").exists():
        shutil.copy2(PLANNING / "READS_AWARE_DEPTH_TRANSLATION.csv", OUT / "Figure_source_A_designs.csv")
    else:
        pd.DataFrame([load_optimum()["selected_design"]]).to_csv(OUT / "Figure_source_A_designs.csv", index=False)
    shutil.copy2(
        PLANNING / "READS_AWARE_OPTIMUM.json",
        OUT / "Figure_source_A_optimum.json",
    )
    shutil.copy2(BRIDGE, OUT / "Figure_source_A_case2_bridge.json")

    ri = pd.read_csv(STEP9 / "PREDICTED_OBSERVED_RI.csv")
    ri[ri["dataset_id"] == "D_PRIMARY_SELECTED"].to_csv(
        OUT / "Figure_source_B_optimal_design_evaluation.csv", index=False
    )
    pd.read_csv(STEP9 / "BIOLOGICAL_PRESERVATION_WITH_BOOTSTRAP.csv").to_csv(
        OUT / "Figure_source_C_optimal_design_biology.csv", index=False
    )
    donor = pd.read_csv(STEP9 / "DONOR_BIOLOGY_SUMMARIES.csv")
    donor[
        donor["dataset_id"].isin(["C_FULL_CELLS_FULL_RNA", "D_PRIMARY_SELECTED"])
    ].to_csv(OUT / "Figure_source_C_optimal_design_donor_level.csv", index=False)
    pd.read_csv(STEP9 / "DE302_EFFECT_RECOVERY.csv").dropna(
        subset=["selected_effect", "full_effect"]
    ).to_csv(OUT / "Figure_source_D_optimal_design_disease_effects.csv", index=False)

    selected = load_optimum()["selected_design"]
    evaluation = json.loads((STEP9 / "STEP9_SUMMARY.json").read_text())
    (OUT / "FIGURE_SCOPE.md").write_text(
        "# Figure scope\n\n"
        "Panel A shows the minimum-budget design using the central "
        "eight-library Case-2 bridge. Panels B--D evaluate the same selected design.\n"
        f"Design: {selected['S_cells_per_donor']} cells/donor; "
        f"{selected['U_UMI_per_cell']:.3f} UMI/cell; "
        f"{selected['R_raw_GEX_read_pairs_per_cell']:.3f} raw GEX read pairs/cell.\n"
        f"Donors: {evaluation['target_donors']}. Scope: {evaluation.get('evaluation_classification', 'post-hoc')}.\n"
        f"RI estimator: {evaluation.get('information_estimator', 'legacy fixed-score')}.\n"
        f"Limitation: {evaluation.get('information_estimator_limitation', 'not independent validation')}.\n"
        "Panel D includes all finite paired effects, including unassigned modules.\n"
    )


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise RuntimeError("immutable minimum-budget figure output directory is not empty")
    OUT.mkdir(parents=True, exist_ok=True)
    original.set_style()

    fig = plt.figure(figsize=(16.8, 13.2))
    outer = fig.add_gridspec(
        2,
        1,
        left=0.060,
        right=0.980,
        bottom=0.065,
        top=0.965,
        height_ratios=[1.0, 2.05],
        hspace=0.20,
    )
    top = outer[0].subgridspec(1, 2, wspace=0.38)
    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    draw_reads_landscape(ax_a)
    original.draw_ri_validation(ax_b)
    original.panel_label(ax_a, "A")
    original.panel_label(ax_b, "B")

    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.85, 1.0], wspace=0.25)
    biology_axes = original.draw_biology_reproduction(fig, bottom[0], panel_letter="C")

    dgrid = bottom[1].subgridspec(
        4, 1, height_ratios=[0.16, 1.00, 1.00, 1.18], hspace=0.62
    )
    dheader = fig.add_subplot(dgrid[0, 0])
    dheader.axis("off")
    dheader.text(0.00, 0.68, "D", fontsize=15, fontweight="bold", color=INK, va="center")
    dheader.text(
        0.12,
        0.68,
        "Disease programs retained",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax_d = fig.add_subplot(dgrid[1:, 0])
    original.draw_de_recovery(ax_d)
    ax_d.set_ylabel("Disease effect (optimal design)")
    ax_d.set_title("", loc="left")
    ax_d.set_anchor("N")

    relabel_new_design(ax_b, biology_axes)
    save_figure(fig, "Figure_SLE_minimum_budget_case_main")
    plt.close(fig)

    fig_a, ax = plt.subplots(figsize=(7.6, 5.8))
    draw_reads_landscape(ax)
    original.panel_label(ax, "A")
    save_figure(fig_a, "Figure_SLE_minimum_budget_design_landscape")
    plt.close(fig_a)

    export_source_data()
    print(f"Wrote minimum-budget publication figures to {OUT}")


if __name__ == "__main__":
    main()
