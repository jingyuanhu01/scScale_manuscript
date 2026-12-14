#!/usr/bin/env python3
"""Build the publication figure for the locked SLE optimal-design case.

All plotted quantities are read from the frozen Step 5/6/9 outputs.  The
script never refits the RMT model or changes the selected design.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.interpolate import RectBivariateSpline
from scipy.stats import pearsonr


ROOT = Path(__file__).resolve().parents[2]
STEP4 = ROOT / "scinfodesign/outputs/142_sle_step4_final_q_depth_law"
STEP5 = ROOT / "scinfodesign/outputs/143_sle_step5_disease_mi"
STEP6 = ROOT / "scinfodesign/outputs/144_sle_step6_dual_optimization"
STEP9 = ROOT / "scinfodesign/outputs/148_sle_step9_one_time_validation"
OUT = ROOT / "scinfodesign/outputs/149_sle_publication_figure"
OUT.mkdir(parents=True, exist_ok=True)


# Restrained, color-blind-friendly palette.
INK = "#182230"
MUTED = "#627184"
GRID = "#DDE5EC"
GLOBAL = "#2474B5"
NAIVE = "#1B9E8A"
GZMH = "#E39A26"
CM = "#8B62B3"
SELECTED = "#E85D4A"
FULL = "#28323C"
GREEN = "#3A9D5D"
LIGHT_BLUE = "#DCECF5"
PILOT = "#F7D9A6"


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.4,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.85,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.13,
        1.075,
        letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="top",
    )


def clean_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, alpha=0.72)
    ax.set_axisbelow(True)


def load_design_surface() -> tuple[np.ndarray, ...]:
    df = pd.read_csv(STEP5 / "DISEASE_GLOBAL_LOCAL_RI_SURFACES.csv")
    global_df = df[(df["mode"] == "global") & (df["count_scenario"] == "deterministic")]
    local_df = df[(df["mode"] != "global") & (df["count_scenario"] == "conservative_q10")]
    s_grid = np.sort(global_df["S"].unique().astype(float))
    u_grid = np.sort(global_df["U"].unique().astype(float))

    def pivot(frame: pd.DataFrame) -> np.ndarray:
        return (
            frame.pivot(index="U", columns="S", values="RI_disease")
            .reindex(index=u_grid, columns=s_grid)
            .to_numpy(float)
        )

    global_ri = pivot(global_df)
    locals_by_mode = [pivot(local_df[local_df["mode"] == mode]) for mode in sorted(local_df["mode"].unique())]
    worst_local = np.nanmin(np.stack(locals_by_mode), axis=0)
    return s_grid, u_grid, global_ri, worst_local


def smooth_surface(
    s_grid: np.ndarray,
    u_grid: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Linear cell axis keeps geometric distances directly interpretable.
    s_dense = np.linspace(s_grid.min(), s_grid.max(), 320)
    u_dense = np.linspace(u_grid.min(), u_grid.max(), 240)
    spline = RectBivariateSpline(u_grid, s_grid, z, kx=2, ky=2, s=0)
    z_dense = spline(u_dense, s_dense)
    return s_dense, u_dense, z_dense


def draw_landscape(ax: plt.Axes) -> None:
    s_grid, u_grid, global_ri, worst_local = load_design_surface()
    sd, ud, gd = smooth_surface(s_grid, u_grid, global_ri)
    _, _, ld = smooth_surface(s_grid, u_grid, worst_local)
    balanced = np.minimum(gd / 0.75, ld / 0.60)

    ss, uu = np.meshgrid(sd, ud)
    resource_million = ss * uu / 1e6
    ax.contour(
        sd, ud, resource_million,
        levels=[0.25, 0.50, 0.75, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        colors=["#B9C2CA"], linewidths=0.85, alpha=0.72,
    )
    feasible = ((gd >= 0.75) & (ld >= 0.60)).astype(float)
    ax.contourf(sd, ud, feasible, levels=[0.5, 1.5], colors=["#DDF3E7"], alpha=0.34)
    global_constraint = "#6C4AA0"
    ax.contour(sd, ud, gd, levels=[0.75], colors=[global_constraint], linewidths=2.25)
    ax.contour(sd, ud, ld, levels=[0.60], colors=[GZMH], linewidths=2.25)

    pilot_rect = Rectangle(
        (100, 250), 350, 2410,
        facecolor=PILOT, edgecolor="#B87321", hatch="///",
        linewidth=1.0, alpha=0.35, zorder=4,
    )
    ax.add_patch(pilot_rect)

    design_s, design_u = 1336.0, 1102.130988
    budget = design_s * design_u
    s_iso = np.linspace(max(100, budget / ud.max()), 5000, 500)
    u_iso = budget / s_iso
    keep = (u_iso >= ud.min()) & (u_iso <= ud.max())
    ax.plot(s_iso[keep], u_iso[keep], color=GREEN, linewidth=1.75, linestyle="--", zorder=6)

    ax.scatter(
        [design_s], [design_u], marker="*", s=230, color=SELECTED,
        edgecolor="white", linewidth=1.2, zorder=8,
    )

    ax.set_xlim(0, 5000)
    ax.set_ylim(250, 2660)
    ax.set_xticks([0, 1000, 2000, 3000, 4000, 5000])
    ax.get_xaxis().set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Cells per donor")
    ax.set_ylabel("RNA depth (UMI per cell)")
    ax.set_title("Minimum-cost design for the SLE study", loc="left", pad=8)
    clean_ax(ax)

    handles = [
        Patch(facecolor=PILOT, edgecolor="#B87321", hatch="///", alpha=0.45, label="Pilot domain"),
        Patch(facecolor="#DDF3E7", edgecolor="white", alpha=0.65, label="Feasible region"),
        Line2D([0], [0], color=GZMH, lw=2.25, label="Local RI constraint"),
        Line2D([0], [0], color=global_constraint, lw=2.25, label="Global RI constraint"),
        Line2D([0], [0], color="#B9C2CA", lw=0.9, label="Equal-cost contours"),
        Line2D([0], [0], color=GREEN, lw=1.8, ls="--", label="Optimal cost contour"),
        Line2D([0], [0], marker="*", ms=11, color="none", markerfacecolor=SELECTED, markeredgecolor="white", label="Optimal solution"),
    ]
    ax.legend(
        handles=handles, loc="upper right", frameon=True, facecolor="white",
        edgecolor="#D7DEE5", framealpha=0.95, ncol=2,
        borderpad=0.6, handlelength=2.4,
    )

def draw_ri_validation(ax: plt.Axes) -> None:
    df = pd.read_csv(STEP9 / "PREDICTED_OBSERVED_RI.csv")
    df = df[df["dataset_id"] == "D_PRIMARY_SELECTED"].copy()
    order = ["global", "local_T4_naive", "local_CytoT_GZMHplus", "local_cM"]
    df["mode"] = pd.Categorical(df["mode"], order, ordered=True)
    df = df.sort_values("mode")
    labels = [
        "Global",
        "Local: Naive CD4 T",
        "Local: GZMH+ cyto. T",
        "Local: Classical monocyte",
    ]
    centers = np.asarray([2.70, 1.80, 0.90, 0.00])
    bar_height = 0.18
    offset = 0.23
    color_full = "#D9E0E5"
    color_prediction = "#DDD2EF"
    edge_prediction = "#6C4AA0"
    color_test = "#E76F51"

    for center, (_, row) in zip(centers, df.iterrows()):
        pred = float(row["RI_predicted_operational"])
        obs = float(row["RI_observed_operational"])
        ax.barh(center + offset, 1.0, height=bar_height, color=color_full, edgecolor="white", linewidth=0.6, zorder=2)
        ax.barh(center, pred, height=bar_height, color=color_prediction, edgecolor=edge_prediction, linewidth=1.0, zorder=3)
        if np.isfinite(obs):
            ax.barh(center - offset, obs, height=bar_height, color=color_test, edgecolor="white", linewidth=0.6, zorder=4)
        ax.text(0.985, center + offset, "1.00", ha="right", va="center", fontsize=6.8, color=INK)
        ax.text(max(pred - 0.018, 0.08), center, f"{pred:.2f}", ha="right", va="center", fontsize=6.8, color=edge_prediction)
        if np.isfinite(obs):
            ax.text(max(obs - 0.018, 0.08), center - offset, f"{obs:.2f}", ha="right", va="center", fontsize=6.8, color="white", zorder=7)
        else:
            ax.text(0.025, center-offset, "Not estimable", ha="left", va="center", fontsize=6.8, color=MUTED)

    ax.axvline(1.0, color=FULL, linewidth=1.0, linestyle=(0, (3, 3)), alpha=0.75)
    ax.set_yticks(centers, labels)
    ax.tick_params(axis="y", labelsize=7.5, pad=2.0)
    finite_ri = df[["RI_predicted_operational", "RI_observed_operational"]].to_numpy(float)
    finite_ri = finite_ri[np.isfinite(finite_ri)]
    ax.set_xlim(0.0, max(1.08, float(finite_ri.max())*1.05) if len(finite_ri) else 1.08)
    ax.set_ylim(-0.55, 3.55)
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Disease-information retention (full data = 1)")
    ax.set_title("Predicted versus tested SLE-information retention", loc="left", pad=8)
    clean_ax(ax, "x")
    ax.legend(
        handles=[
            Patch(facecolor=color_full, edgecolor="white", label="Full data"),
            Patch(facecolor=color_prediction, edgecolor=edge_prediction, label="RMT prediction"),
            Patch(facecolor=color_test, edgecolor="white", label="Real optimal-design test"),
        ],
        loc="upper left", frameon=False, ncol=2, columnspacing=1.0,
        handlelength=1.7, handletextpad=0.45,
    )

def draw_biology(ax: plt.Axes) -> None:
    df = pd.read_csv(STEP9 / "BIOLOGICAL_PRESERVATION_WITH_BOOTSTRAP.csv")
    endpoint_order = [
        "BIO1_NAIVE_CD4",
        "BIO2_CLASSICAL_MONOCYTE",
        "BIO3_GZMH_CD8",
        "BIO4_CM_UP_PAN",
        "BIO5_CM_UP_MONOCYTE",
        "BIO6_IFN_NAIVE_LINK_PAN",
        "BIO7_IFN_NAIVE_LINK_MONOCYTE",
    ]
    df = df.set_index("endpoint_id").loc[endpoint_order].reset_index()
    labels = {
        "BIO1_NAIVE_CD4": "Naive CD4 T abundance",
        "BIO2_CLASSICAL_MONOCYTE": "Classical monocyte abundance",
        "BIO3_GZMH_CD8": "GZMH+ cytotoxic group abundance",
        "BIO4_CM_UP_PAN": "Monocyte pan-IFN program",
        "BIO5_CM_UP_MONOCYTE": "Monocyte-specific IFN program",
        "BIO6_IFN_NAIVE_LINK_PAN": "Pan-IFN–naive CD4 association",
        "BIO7_IFN_NAIVE_LINK_MONOCYTE": "Monocyte IFN–naive CD4 association",
    }
    category = {
        "BIO1_NAIVE_CD4": "Cell composition",
        "BIO2_CLASSICAL_MONOCYTE": "Cell composition",
        "BIO3_GZMH_CD8": "Cell composition",
        "BIO4_CM_UP_PAN": "IFN expression",
        "BIO5_CM_UP_MONOCYTE": "IFN expression",
        "BIO6_IFN_NAIVE_LINK_PAN": "Cross-cell association",
        "BIO7_IFN_NAIVE_LINK_MONOCYTE": "Cross-cell association",
    }
    cat_color = {
        "Cell composition": GLOBAL,
        "IFN expression": CM,
        "Cross-cell association": NAIVE,
    }
    y = np.asarray([6.75, 5.90, 5.05, 3.55, 2.70, 1.20, 0.35])

    group_bands = [
        (4.70, 7.25, "CELL COMPOSITION", "#EDF5FA", GLOBAL),
        (2.35, 4.05, "IFN EXPRESSION", "#F4EFF8", CM),
        (0.00, 1.70, "CROSS-CELL ASSOCIATION", "#EAF6F3", NAIVE),
    ]
    for ymin, ymax, title, face, color in group_bands:
        ax.axhspan(ymin, ymax, color=face, alpha=0.72, zorder=0)
        ax.text(
            -1.33, ymax - 0.10, title,
            ha="left", va="top", fontsize=6.8,
            color=color, fontweight="bold", zorder=1,
        )

    ax.axvspan(-1.10, -0.90, color="#DCE8EC", alpha=0.55, zorder=0)
    ax.axvspan(0.90, 1.10, color="#DCE8EC", alpha=0.55, zorder=0)
    ax.axvline(-1.0, color=FULL, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.65)
    ax.axvline(1.0, color=FULL, linewidth=0.8, linestyle=(0, (3, 3)), alpha=0.65)
    ax.axvline(0.0, color="#7C8993", linewidth=1.0, alpha=0.85)

    for yi, (_, row) in zip(y, df.iterrows()):
        full_effect = float(row["full_effect"])
        selected_effect = float(row["selected_effect"])
        full_norm = float(np.sign(full_effect))
        selected_norm = selected_effect / abs(full_effect)

        ax.plot(
            [full_norm, selected_norm], [yi, yi],
            color="#9BA9B3", linewidth=2.3,
            solid_capstyle="round", zorder=2,
        )
        ax.scatter(
            full_norm, yi, s=48, marker="o",
            facecolor="white", edgecolor=FULL,
            linewidth=1.3, zorder=3,
        )
        ax.scatter(
            selected_norm, yi, s=62, marker="D",
            facecolor=SELECTED, edgecolor="white",
            linewidth=0.9, zorder=4,
        )
        effect_direction = 1.0 if selected_norm >= 0 else -1.0
        label_direction = effect_direction if abs(selected_norm) >= 1.0 else -effect_direction
        ax.text(
            selected_norm + 0.052 * label_direction, yi,
            f"{abs(selected_norm):.2f}×",
            ha="left" if label_direction > 0 else "right",
            va="center", fontsize=7.0,
            color=SELECTED, fontweight="bold", zorder=5,
        )

    ax.set_yticks(y, [labels[x] for x in df["endpoint_id"]])
    for tick, endpoint in zip(ax.get_yticklabels(), df["endpoint_id"]):
        tick.set_color(cat_color[category[endpoint]])

    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.12, 7.38)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_xlabel("Effect relative to full data  (← lower / negative   |   higher / positive →)")
    ax.set_title("Selected design retains seven SLE findings", loc="left", pad=8)
    clean_ax(ax, "x")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                   markeredgecolor=FULL, markeredgewidth=1.2, markersize=6.0,
                   label="Full data"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=SELECTED,
                   markeredgecolor="white", markersize=6.2,
                   label="Optimal design"),
        ],
        loc="upper right", frameon=True, facecolor="white",
        edgecolor="#D7DEE5", framealpha=0.95, ncol=2,
        columnspacing=0.9, handletextpad=0.4, borderpad=0.45,
    )


def _effect_lookup() -> dict[tuple[str, str], float]:
    table = pd.read_csv(STEP9 / "BIOLOGICAL_SENTINEL_EFFECTS.csv")
    table = table[table["stratum"].isin(["meta_IVW", "meta_FisherZ"])]
    return {
        (str(row["dataset_id"]), str(row["endpoint_id"])): float(row["estimate"])
        for _, row in table.iterrows()
    }


def _violin_distributions(
    ax: plt.Axes,
    frame: pd.DataFrame,
    variables: list[str],
    labels: list[str],
    endpoints: list[str],
    effects: dict[tuple[str, str], float],
    dataset_id: str,
    *,
    scale: float,
    effect_scale: float,
    ylim: tuple[float, float],
    ylabel: str,
    show_legend: bool = False,
) -> None:
    disease_groups = [
        ("normal", "Healthy", "#4C78A8", -0.18),
        ("systemic lupus erythematosus", "SLE", SELECTED, 0.18),
    ]
    rng = np.random.default_rng(20220822)
    centers = np.arange(len(variables), dtype=float)
    for j, variable in enumerate(variables):
        for disease, _, color, offset in disease_groups:
            values = frame.loc[frame["disease"].eq(disease), variable].dropna().to_numpy(float) * scale
            pos = centers[j] + offset
            violin = ax.violinplot(
                [values], positions=[pos], widths=0.31,
                showmeans=False, showmedians=False, showextrema=False,
                bw_method=0.30,
            )
            body = violin["bodies"][0]
            body.set_facecolor(color)
            body.set_edgecolor("white")
            body.set_linewidth(0.7)
            body.set_alpha(0.62)
            q25, med, q75 = np.quantile(values, [0.25, 0.50, 0.75])
            ax.plot([pos, pos], [q25, q75], color=color, linewidth=3.0, solid_capstyle="round", zorder=4)
            ax.scatter(pos, med, s=20, color="white", edgecolor=color, linewidth=0.8, zorder=5)
            jitter = rng.normal(pos, 0.028, len(values))
            ax.scatter(jitter, values, s=4.8, color=color, alpha=0.20, linewidth=0, zorder=2)
        effect = effects[(dataset_id, endpoints[j])] * effect_scale
        unit = " pp" if effect_scale == 100.0 else ""
        ax.text(
            centers[j], 0.965, f"Δ={effect:+.1f}{unit}",
            transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=6.9, color=INK, fontweight="bold",
        )

    ax.set_xticks(centers, labels)
    ax.set_xlim(-0.55, len(variables) - 0.45)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    clean_ax(ax, "y")
    if show_legend:
        ax.legend(
            handles=[
                Patch(facecolor="#4C78A8", edgecolor="white", alpha=0.70, label="Healthy"),
                Patch(facecolor=SELECTED, edgecolor="white", alpha=0.70, label="SLE"),
            ],
            loc="upper right", bbox_to_anchor=(0.99, 0.88),
            frameon=True, facecolor="white", edgecolor="none", framealpha=0.86,
            ncol=2, columnspacing=0.8, handlelength=1.3, handletextpad=0.4,
        )


def _sle_scatter(
    ax: plt.Axes,
    frame: pd.DataFrame,
    xvar: str,
    xlabel: str,
    meta_r: float,
    *,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    show_ylabel: bool,
    show_legend: bool = False,
) -> None:
    data = frame[frame["disease"].eq("systemic lupus erythematosus")].copy()
    ancestry_styles = [
        ("Asian", "#E39A26", "o"),
        ("European American", "#4C78A8", "o"),
    ]
    for ancestry, color, marker in ancestry_styles:
        d = data[data["ancestry"].eq(ancestry)].dropna(subset=[xvar, "fraction_T4_naive"])
        x = d[xvar].to_numpy(float)
        y = 100.0 * d["fraction_T4_naive"].to_numpy(float)
        ax.scatter(x, y, s=13, color=color, marker=marker, alpha=0.58, edgecolor="white", linewidth=0.25, zorder=2)
        if len(x) >= 3 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            xx = np.linspace(max(xlim[0], np.min(x)), min(xlim[1], np.max(x)), 100)
            ax.plot(xx, intercept + slope * xx, color=color, linewidth=1.6, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Naive CD4 T (%)" if show_ylabel else "")
    ax.text(
        0.04, 0.94, rf"$r_{{meta}}={meta_r:.2f}$",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.1, color=INK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.82),
    )
    clean_ax(ax, "both")
    if show_legend:
        ax.legend(
            handles=[
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#E39A26", markersize=5.0, label="Asian"),
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#4C78A8", markersize=5.0, label="European"),
            ],
            loc="upper right", frameon=False, fontsize=6.8,
            handletextpad=0.3, borderpad=0.2,
        )


def draw_biology_reproduction(fig: plt.Figure, spec, panel_letter: str = "C") -> list[plt.Axes]:
    donor = pd.read_csv(STEP9 / "DONOR_BIOLOGY_SUMMARIES.csv")
    full_id = "C_FULL_CELLS_FULL_RNA"
    selected_id = "D_PRIMARY_SELECTED"
    frames = {
        full_id: donor[donor["dataset_id"].eq(full_id)].copy(),
        selected_id: donor[donor["dataset_id"].eq(selected_id)].copy(),
    }
    effects = _effect_lookup()

    grid = spec.subgridspec(
        4, 2, height_ratios=[0.16, 1.00, 1.00, 1.18],
        hspace=0.62, wspace=0.22,
    )
    header = fig.add_subplot(grid[0, :])
    header.axis("off")
    header.text(0.00, 0.68, panel_letter, fontsize=15, fontweight="bold", color=INK, va="center")
    header.text(
        0.045, 0.68, "RMT design reproduces SLE biology",
        fontsize=13.0, fontweight="bold", color=INK, va="center",
    )

    ax_comp_full = fig.add_subplot(grid[1, 0])
    ax_comp_selected = fig.add_subplot(grid[1, 1])
    ax_ifn_full = fig.add_subplot(grid[2, 0])
    ax_ifn_selected = fig.add_subplot(grid[2, 1])
    left_scatter = grid[3, 0].subgridspec(1, 2, wspace=0.34)
    right_scatter = grid[3, 1].subgridspec(1, 2, wspace=0.34)
    ax_pan_full = fig.add_subplot(left_scatter[0, 0])
    ax_mono_full = fig.add_subplot(left_scatter[0, 1])
    ax_pan_selected = fig.add_subplot(right_scatter[0, 0])
    ax_mono_selected = fig.add_subplot(right_scatter[0, 1])

    comp_vars = ["fraction_T4_naive", "fraction_cM", "fraction_CytoT_GZMHplus"]
    comp_labels = ["Naive CD4 T\n↓", "Classical mono.\n↑", "GZMH+ cyto. T\n↑"]
    comp_endpoints = ["BIO1_NAIVE_CD4", "BIO2_CLASSICAL_MONOCYTE", "BIO3_GZMH_CD8"]
    comp_values = np.concatenate([
        frames[dataset][comp_vars].to_numpy(float).ravel() * 100.0
        for dataset in (full_id, selected_id)
    ])
    comp_ylim = (0.0, float(np.nanmax(comp_values) * 1.08))

    ifn_vars = ["module_Up_Pan", "module_Up_Monocyte"]
    ifn_labels = ["Pan-IFN\n↑", "Monocyte IFN\n↑"]
    ifn_endpoints = ["BIO4_CM_UP_PAN", "BIO5_CM_UP_MONOCYTE"]
    ifn_values = np.concatenate([
        frames[dataset][ifn_vars].to_numpy(float).ravel()
        for dataset in (full_id, selected_id)
    ])
    ifn_min, ifn_max = float(np.nanmin(ifn_values)), float(np.nanmax(ifn_values))
    ifn_pad = 0.08 * (ifn_max - ifn_min)
    ifn_ylim = (ifn_min - ifn_pad, ifn_max + ifn_pad)

    _violin_distributions(
        ax_comp_full, frames[full_id], comp_vars, comp_labels, comp_endpoints,
        effects, full_id, scale=100.0, effect_scale=100.0,
        ylim=comp_ylim, ylabel="Donor cell abundance (%)",
    )
    _violin_distributions(
        ax_comp_selected, frames[selected_id], comp_vars, comp_labels, comp_endpoints,
        effects, selected_id, scale=100.0, effect_scale=100.0,
        ylim=comp_ylim, ylabel="", show_legend=True,
    )
    ax_comp_full.set_title("Full data", loc="center", y=1.02, pad=4, color=FULL)
    ax_comp_selected.set_title("RMT optimal design", loc="center", y=1.02, pad=4, color=SELECTED)
    ax_comp_selected.set_yticklabels([])

    _violin_distributions(
        ax_ifn_full, frames[full_id], ifn_vars, ifn_labels, ifn_endpoints,
        effects, full_id, scale=1.0, effect_scale=1.0,
        ylim=ifn_ylim, ylabel="Donor IFN module score",
    )
    _violin_distributions(
        ax_ifn_selected, frames[selected_id], ifn_vars, ifn_labels, ifn_endpoints,
        effects, selected_id, scale=1.0, effect_scale=1.0,
        ylim=ifn_ylim, ylabel="",
    )
    ax_ifn_selected.set_yticklabels([])

    cases = pd.concat([
        frame[frame["disease"].eq("systemic lupus erythematosus")]
        for frame in frames.values()
    ], ignore_index=True)
    yvals = 100.0 * cases["fraction_T4_naive"].to_numpy(float)
    ypad = 0.06 * (np.nanmax(yvals) - np.nanmin(yvals))
    scatter_ylim = (max(0.0, float(np.nanmin(yvals) - ypad)), float(np.nanmax(yvals) + ypad))
    xlims = {}
    for var in ifn_vars:
        vals = cases[var].to_numpy(float)
        pad = 0.07 * (np.nanmax(vals) - np.nanmin(vals))
        xlims[var] = (float(np.nanmin(vals) - pad), float(np.nanmax(vals) + pad))

    _sle_scatter(
        ax_pan_full, frames[full_id], "module_Up_Pan", "Pan-IFN score",
        effects[(full_id, "BIO6_IFN_NAIVE_LINK_PAN")],
        xlim=xlims["module_Up_Pan"], ylim=scatter_ylim, show_ylabel=True,
    )
    _sle_scatter(
        ax_mono_full, frames[full_id], "module_Up_Monocyte", "Monocyte IFN score",
        effects[(full_id, "BIO7_IFN_NAIVE_LINK_MONOCYTE")],
        xlim=xlims["module_Up_Monocyte"], ylim=scatter_ylim, show_ylabel=False,
    )
    _sle_scatter(
        ax_pan_selected, frames[selected_id], "module_Up_Pan", "Pan-IFN score",
        effects[(selected_id, "BIO6_IFN_NAIVE_LINK_PAN")],
        xlim=xlims["module_Up_Pan"], ylim=scatter_ylim, show_ylabel=False,
    )
    _sle_scatter(
        ax_mono_selected, frames[selected_id], "module_Up_Monocyte", "Monocyte IFN score",
        effects[(selected_id, "BIO7_IFN_NAIVE_LINK_MONOCYTE")],
        xlim=xlims["module_Up_Monocyte"], ylim=scatter_ylim, show_ylabel=False,
        show_legend=True,
    )
    for ax in (ax_mono_full, ax_pan_selected, ax_mono_selected):
        ax.set_yticklabels([])

    ax_comp_full.text(-0.22, 0.50, "CELL\nCOMPOSITION", transform=ax_comp_full.transAxes,
                      rotation=90, ha="center", va="center", fontsize=8.2,
                      color=GLOBAL, fontweight="bold")
    ax_ifn_full.text(-0.22, 0.50, "IFN\nEXPRESSION", transform=ax_ifn_full.transAxes,
                     rotation=90, ha="center", va="center", fontsize=8.2,
                     color=CM, fontweight="bold")
    ax_pan_full.text(-0.50, 0.50, "CROSS-CELL\nASSOCIATION", transform=ax_pan_full.transAxes,
                     rotation=90, ha="center", va="center", fontsize=8.2,
                     color=NAIVE, fontweight="bold")

    return [
        ax_comp_full, ax_comp_selected, ax_ifn_full, ax_ifn_selected,
        ax_pan_full, ax_mono_full, ax_pan_selected, ax_mono_selected,
    ]


def draw_de_recovery(ax: plt.Axes) -> None:
    df = pd.read_csv(STEP9 / "DE302_EFFECT_RECOVERY.csv").dropna(subset=["selected_effect", "full_effect"]).copy()
    df = df.loc[np.isfinite(df["selected_effect"]) & np.isfinite(df["full_effect"])].copy()
    df["module"] = df["module"].fillna("Unassigned")
    module_order = ["Up-Pan", "Up-Monocyte", "Up-T", "Up-B", "Down-Pan", "Down-Monocyte"]
    module_order += sorted(set(df["module"])-set(module_order))
    module_colors = {
        "Up-Pan": "#4867AA",
        "Up-Monocyte": "#E07B39",
        "Up-T": "#55A868",
        "Up-B": "#B279A2",
        "Down-Pan": "#6B7785",
        "Down-Monocyte": "#D4A72C",
    }
    for module in module_order:
        d = df[df["module"] == module]
        ax.scatter(
            d["full_effect"],
            d["selected_effect"],
            s=12,
            alpha=0.42,
            color=module_colors.get(module, "#999999"),
            edgecolors="none",
            rasterized=True,
            label=module.replace("Monocyte", "Mono."),
        )

    values = df[["selected_effect", "full_effect"]].to_numpy(float)
    lim = (min(-1.52, float(values.min())-.1), max(2.92, float(values.max())+.1)) if len(df) else (-1.52, 2.92)
    ax.plot(lim, lim, color=FULL, linewidth=1.15, linestyle=(0, (4, 3)), alpha=0.85)
    ax.axhline(0, color=GRID, linewidth=0.7)
    ax.axvline(0, color=GRID, linewidth=0.7)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Disease effect using full data")
    ax.set_ylabel("Disease effect using selected design")
    ax.set_title("Cell-type disease programs recovered", loc="left", pad=8)
    clean_ax(ax)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#D8E0E7",
        framealpha=0.94,
        ncol=3,
        fontsize=6.7,
        columnspacing=0.45,
        handletextpad=0.25,
        markerscale=1.05,
        borderpad=0.40,
    )


def save_figure(fig: plt.Figure, stem: str, dpi: int = 450) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")


def export_source_data() -> None:
    ri = pd.read_csv(STEP9 / "PREDICTED_OBSERVED_RI.csv")
    ri[ri["dataset_id"] == "D_PRIMARY_SELECTED"].to_csv(OUT / "Figure_source_B_information.csv", index=False)
    pd.read_csv(STEP9 / "BIOLOGICAL_PRESERVATION_WITH_BOOTSTRAP.csv").to_csv(
        OUT / "Figure_source_C_biology.csv", index=False
    )
    donor_biology = pd.read_csv(STEP9 / "DONOR_BIOLOGY_SUMMARIES.csv")
    donor_biology[donor_biology["dataset_id"].isin([
        "C_FULL_CELLS_FULL_RNA", "D_PRIMARY_SELECTED"
    ])].to_csv(OUT / "Figure_source_C_donor_level.csv", index=False)
    de = pd.read_csv(STEP9 / "DE302_EFFECT_RECOVERY.csv").dropna(subset=["selected_effect", "full_effect"])
    de.to_csv(OUT / "Figure_source_D_disease_effects.csv", index=False)


def main() -> None:
    set_style()

    # Main case figure: design and information validation on top; paired
    # biological reproduction and gene-program recovery below.
    fig = plt.figure(figsize=(16.8, 13.2))
    outer = fig.add_gridspec(
        2, 1, left=0.060, right=0.980, bottom=0.055, top=0.965,
        height_ratios=[1.0, 2.05], hspace=0.20,
    )
    top = outer[0].subgridspec(1, 2, wspace=0.38)
    ax_a = fig.add_subplot(top[0, 0])
    ax_b = fig.add_subplot(top[0, 1])
    draw_landscape(ax_a)
    draw_ri_validation(ax_b)
    panel_label(ax_a, "A")
    panel_label(ax_b, "B")

    bottom = outer[1].subgridspec(1, 2, width_ratios=[1.85, 1.0], wspace=0.25)
    draw_biology_reproduction(fig, bottom[0], panel_letter="C")

    dgrid = bottom[1].subgridspec(
        4, 1, height_ratios=[0.16, 1.00, 1.00, 1.18], hspace=0.62
    )
    dheader = fig.add_subplot(dgrid[0, 0])
    dheader.axis("off")
    dheader.text(0.00, 0.68, "D", fontsize=15, fontweight="bold", color=INK, va="center")
    dheader.text(
        0.12, 0.68, "Cell-type disease programs recovered",
        fontsize=13.0, fontweight="bold", color=INK, va="center",
    )
    ax_d_main = fig.add_subplot(dgrid[1:, 0])
    draw_de_recovery(ax_d_main)
    ax_d_main.set_title("", loc="left")
    ax_d_main.set_anchor("N")

    save_figure(fig, "Figure_SLE_case_main")
    plt.close(fig)

    # Stand-alone design landscape.
    fig_a, ax = plt.subplots(figsize=(7.2, 5.6))
    draw_landscape(ax)
    panel_label(ax, "A")
    save_figure(fig_a, "Figure_SLE_design_landscape")
    plt.close(fig_a)

    # Stand-alone paired reproduction panel for slides and the three-case summary.
    fig_c = plt.figure(figsize=(13.2, 10.0))
    cgrid = fig_c.add_gridspec(1, 1, left=0.075, right=0.980, bottom=0.070, top=0.970)
    draw_biology_reproduction(fig_c, cgrid[0], panel_letter="C")
    save_figure(fig_c, "Figure_SLE_biological_validation")
    save_figure(fig_c, "Figure_SLE_full_vs_optimal_biology")
    plt.close(fig_c)

    # The 302-gene recovery plot is retained as a separate supporting result.
    fig_d, ax_d = plt.subplots(figsize=(6.9, 5.7))
    draw_de_recovery(ax_d)
    panel_label(ax_d, "D")
    save_figure(fig_d, "Figure_SLE_302_gene_recovery")
    plt.close(fig_d)

    export_source_data()
    print(f"Wrote publication figures to {OUT}")


if __name__ == "__main__":
    main()
