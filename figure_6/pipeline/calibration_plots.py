"""Final panel renderers from saved numerical results."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter, FuncFormatter
from scipy.stats import pearsonr, spearmanr


def panel_a(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    H = out
    O = out
    I = root / "results/source_tables"
    a = json.loads((I / "calibration_verified.json").read_text())
    d = pd.read_csv(I / "calibration_curves.csv")
    meta = pd.read_csv(I / "calibration_burnins.csv").set_index("burn_id")
    groups = [
        "new_line_new_drug",
        "new_line_old_drug",
        "old_line_new_drug",
        "old_line_old_drug",
        "random",
    ]
    labels = [
        "New line × new drug (4)",
        "New line × old drug (4)",
        "Old line × new drug (4)",
        "Old line × old drug (4)",
        "Random (16)",
    ]
    colors = ["#8C3F8D", "#D58A18", "#2878B5", "#555555", "#16816D"]
    plt.rcParams.update({"font.size": 21.0, "xtick.labelsize": 21.0, "ytick.labelsize": 21.0})
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharex=True, sharey=True)
    for ax, bid in zip(axes.flat, sorted(meta.index)):
        for group, color, label in zip(groups, colors, labels):
            sub = d[d.burn_id.eq(bid) & d.group.eq(group)]
            assert sub.trajectory_id.nunique() == a["per_burn"][group]
            for _, t in sub.groupby("trajectory_id"):
                t = t.sort_values("added_cells")
                ax.plot(
                    t.added_cells,
                    t.gain_from_baseline,
                    color=color,
                    alpha=0.13,
                    lw=0.65,
                )
            m = sub.groupby("added_cells").gain_from_baseline.mean()
            ax.plot(m.index, m.values, color=color, lw=2, label=label)
        ax.set_title(
            bid + "  |  " + meta.loc[bid, "cell_lines"].replace(";", " + "),
            fontsize=21.0,
            pad=10,
        )
        ax.set_xlim(0, 8400)
        ax.set_xticks([0, 4000, 8000])
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.axhline(0, color="#999999", lw=0.6)
        ax.grid(alpha=0.12)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Added cells per trajectory", y=0.185, fontsize=25.2)
    fig.supylabel("Information gain from burn-in", x=0.012, fontsize=25.2)
    handles, legend = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.058),
        ncol=3,
        frameon=False,
        fontsize=21.0,
        columnspacing=1.6,
        labelspacing=0.6,
    )
    fig.subplots_adjust(
        left=0.09, right=0.99, bottom=0.265, top=0.96, wspace=0.25, hspace=0.40
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(H / ("FigureS22_A." + ext), dpi=200)
    plt.close(fig)
    plt.close("all")


def panel_b(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    H = out
    O = out
    I = root / "results/source_tables"
    d = pd.read_csv(I / "increment_predictions.csv")
    a = pd.read_csv(I / "trajectory_amplitudes.csv").set_index("trajectory_id")
    s = json.loads((I / "early_calibration.json").read_text())["s"]
    groups = ["random", "new_line_new_drug", "new_line_old_drug"]
    labels = ["Random", "New line / new drug", "New line / old drug"]
    burns = ["B01", "B02"]
    colors = ["#2878B5", "#D1495B"]
    plt.rcParams.update(
        {
            "font.size": 21.0,
            "axes.labelsize": 25.2,
            "xtick.labelsize": 21.0,
            "ytick.labelsize": 21.0,
            "legend.fontsize": 19.6,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, sharey=True)
    x = np.linspace(0, 900, 400)
    records = []
    for row, (group, label) in enumerate(zip(groups, labels)):
        for col, (bid, color) in enumerate(zip(burns, colors)):
            ax = axes[row, col]
            q = d[d.group.eq(group) & d.burn_id.eq(bid)]
            tid = sorted(q.trajectory_id.unique())[0]
            q = q[q.trajectory_id.eq(tid) & q.step.le(10)].sort_values("step")
            assert len(q) == 10
            ax.plot(
                q.previously_acquired_mixture_cells,
                q.observed_delta_I,
                color=color,
                lw=0.8,
                marker="o",
                markersize=4,
                alpha=0.85,
                zorder=4,
            )
            ax.plot(
                x,
                float(a.loc[tid, "C"]) * np.log1p(100 / ((x + s) * (x + s + 101))),
                color=color,
                lw=2.5,
                zorder=3,
            )
            ax.axhline(0, color="#999999", lw=0.7)
            ax.set_xlim(-20, 920)
            ax.set_xticks([0, 300, 600, 900])
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(-3, 3), useMathText=True
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.12)
            if row == 0:
                ax.set_title(bid, fontsize=25.2, pad=12)
            if col == 0:
                ax.set_ylabel(label.replace(" / ", " /\n"), fontsize=22.4, labelpad=16)
            records.append(
                dict(
                    burn_id=bid, group=group, trajectory_id=tid, fit_s=s, fit_rounds=10
                )
            )
    fig.supxlabel("Previously acquired mixture cells", fontsize=25.2, y=0.065)
    fig.supylabel(r"$\Delta I$ per 100-cell batch", fontsize=25.2, x=0.015)
    fig.legend(
        [
            Line2D([], [], color="#555555", lw=0.8, marker="o", markersize=4),
            Line2D([], [], color="#555555", lw=2.5),
        ],
        ["Measured", "Finite fit"],
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.57, 0.005),
    )
    fig.tight_layout(rect=[0.05, 0.11, 1, 1], h_pad=1.4, w_pad=1.3)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(H / f"FigureS22_B.{ext}", dpi=200)
    pd.DataFrame(records).to_csv(H / "FigureS22_B_manifest.csv", index=False)
    plt.close("all")


def panel_c(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    H = out
    O = out
    I = root / "results/source_tables"
    r = pd.read_csv(I / "trajectory_s.csv")
    groups = ["random", "new_line_new_drug", "new_line_old_drug"]
    burns = ["B01", "B02", "B03"]
    colors = ["#2878B5", "#D1495B", "#16816D"]
    stats = (
        r.groupby(["group", "burn_id"]).s.agg(["count", "mean", "std"]).reset_index()
    )
    stats.to_csv(H / "trajectory_s_B01_B03_variability.csv", index=False)
    plt.rcParams.update(
        {
            "font.size": 21.0,
            "axes.labelsize": 25.2,
            "xtick.labelsize": 21.0,
            "ytick.labelsize": 21.0,
            "legend.fontsize": 19.6,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for row, g in enumerate(groups):
        for bi, (bid, col) in enumerate(zip(burns, colors)):
            q = r[r.group.eq(g) & r.burn_id.eq(bid)].sort_values("trajectory_id")
            y = row + (bi - 1) * 0.22
            mean = q.s.mean()
            sd = q.s.std(ddof=1)
            ax.scatter(
                q.s,
                y + np.linspace(-0.045, 0.045, len(q)),
                s=32,
                color=col,
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )
            ax.errorbar(
                mean,
                y,
                xerr=sd,
                fmt="D",
                color=col,
                markersize=6,
                elinewidth=2.2,
                capsize=5,
                capthick=1.6,
                zorder=4,
            )
    ax.set_yticks(range(3), ["Random", "New line / new drug", "New line / old drug"])
    ax.set_ylim(2.45, -0.45)
    ax.set_xlim(left=0)
    ax.set_xlabel("$s$ (mixture cells)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.12)
    handles = [
        Line2D([], [], marker="D", ls="-", color=c, label=b, markersize=6)
        for b, c in zip(burns, colors)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.62, 0.015),
        title="Mean ± SD",
    )
    fig.tight_layout(rect=[0, 0.17, 1, 1])
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(H / f"FigureS22_C.{ext}", dpi=200)
    plt.close("all")


def panel_d(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    H = out
    O = out
    I = root / "results/source_tables"
    r = pd.read_csv(root / "results/model_fitting/calibration_endpoints.csv")
    fit = json.loads((root / "config/PARAMETERS.json").read_text())
    A = fit["A"]
    theta = np.array([fit["theta_cell_per_1000"], fit["theta_drug_per_1000"]])
    groups = [
        "new_line_new_drug",
        "new_line_old_drug",
        "old_line_new_drug",
        "old_line_old_drug",
        "random",
    ]
    labels = [
        "New line / new drug",
        "New line / old drug",
        "Old line / new drug",
        "Old line / old drug",
        "Random",
    ]
    colors = ["#8C3F8D", "#D58A18", "#2878B5", "#555555", "#16816D"]
    plt.rcParams.update(
        {
            "font.size": 21.0,
            "axes.labelsize": 23.8,
            "xtick.labelsize": 19.6,
            "ytick.labelsize": 19.6,
            "legend.fontsize": 18.2,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for col, feature in enumerate(["Ncell", "Ndrug"]):
        ax = axes[col]
        for group, color in zip(groups, colors):
            allowed = (
                ["new_line_new_drug", "random", "old_line_old_drug"]
                if col == 0
                else ["old_line_new_drug", "old_line_old_drug"]
            )
            if group not in allowed:
                continue
            q = r[r.group.eq(group)]
            ax.scatter(
                q[feature],
                q.target_amplitude,
                s=23,
                color=color,
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )
            other = "Ndrug" if col == 0 else "Ncell"
            gx = np.linspace(q[feature].min(), q[feature].max(), 250)
            gy = (
                A
                * np.exp(-theta[col] * gx / 1000)
                * np.mean(np.exp(-theta[1 - col] * q[other] / 1000))
            )
            if q[feature].nunique() == 1:
                ax.scatter(
                    gx[0],
                    gy[0],
                    s=85,
                    marker="D",
                    color=color,
                    edgecolors="black",
                    linewidths=0.7,
                    zorder=6,
                )
            else:
                ax.plot(gx, gy, color=color, lw=2.5, zorder=4)
        ax.axhline(0, color="#999999", lw=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.12)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(4, 4), useMathText=True)
        ax.set_xlabel(
            "Pilot "
            + ("$N_{\\mathrm{cell}}$" if col == 0 else "$N_{\\mathrm{drug}}$")
            + " (cells)"
        )
    axes[0].set_ylabel("Fitted amplitude $C$")
    for col, ax in enumerate(axes):
        allowed = (
            ["new_line_new_drug", "random", "old_line_old_drug"]
            if col == 0
            else ["old_line_new_drug", "old_line_old_drug"]
        )
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="-",
                color=colors[groups.index(g)],
                markersize=6,
                label=labels[groups.index(g)],
            )
            for g in allowed
        ]
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            ncol=1,
            frameon=False,
        )
    fig.subplots_adjust(left=0.10, right=0.98, top=0.96, bottom=0.32, wspace=0.12)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(H / f"FigureS22_D.{ext}", dpi=190, bbox_inches="tight")
    plt.close("all")


def panel_e(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight", "savefig.pad_inches": 0.25})
    H = out
    O = out
    I = root / "results/source_tables"
    r = pd.read_csv(I / "similarity_predictions.csv")
    groups = [
        "new_line_new_drug",
        "new_line_old_drug",
        "old_line_new_drug",
        "old_line_old_drug",
        "random",
    ]
    labels = [
        "New line / new drug",
        "New line / old drug",
        "Old line / new drug",
        "Old line / old drug",
        "Random",
    ]
    colors = ["#8C3F8D", "#D58A18", "#2878B5", "#555555", "#16816D"]
    rows = []
    predrows = []
    plt.rcParams.update(
        {
            "font.size": 19.6,
            "axes.labelsize": 22.4,
            "xtick.labelsize": 16.8,
            "ytick.labelsize": 16.8,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(5, 2, figsize=(11, 14), sharey=True)
    for i, (g, label, color) in enumerate(zip(groups, labels, colors)):
        q = r[r.group.eq(g)]
        y = q.round10_endpoint_ratio.to_numpy()
        for j, (feature, title) in enumerate(
            [
                ("similarity_cell", "PRnet minimum-line similarity"),
                ("similarity_drug", "PRnet minimum-drug similarity"),
            ]
        ):
            x = q[feature].to_numpy()
            design = np.c_[np.ones(len(x)), x]
            coef = np.linalg.lstsq(design, y, rcond=None)[0]
            yp = design @ coef
            assert np.allclose(design.T @ (y - yp), 0, atol=1e-9)
            rows.append(
                dict(
                    group=g,
                    feature=feature,
                    n=len(q),
                    intercept=float(coef[0]),
                    slope=float(coef[1]),
                    pearson_r=float(pearsonr(x, y).statistic),
                    spearman_r=float(spearmanr(x, y).statistic),
                    R2=float(1 - np.sum((y - yp) ** 2) / np.sum((y - y.mean()) ** 2)),
                )
            )
            for tid, observed, p in zip(q.trajectory_id, y, yp):
                predrows.append(
                    dict(
                        trajectory_id=tid,
                        group=g,
                        feature=feature,
                        observed_ratio=observed,
                        predicted_ratio=p,
                    )
                )
            ax = axes[i, j]
            ax.scatter(x, y, s=27, alpha=0.6, color=color, edgecolors="none")
            gx = np.linspace(x.min(), x.max(), 200)
            ax.plot(gx, coef[0] + coef[1] * gx, color=color, lw=2.5)
            ax.axhline(1, color="#999999", lw=0.7, ls="--")
            ax.axhline(0, color="#AAAAAA", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.12)
            ax.set_xlabel(title.replace("PRnet ", "PRnet\n"))
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            if j == 0:
                ax.set_ylabel(label.replace(" / ", " /\n"), fontsize=19.6)
    fig.supylabel("Round-10 gain / coverage-predicted gain", fontsize=25.2, x=0.015)
    fig.subplots_adjust(
        left=0.17, right=0.98, bottom=0.05, top=0.98, hspace=0.75, wspace=0.25
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(H / f"FigureS22_E.{ext}", dpi=180, bbox_inches="tight")
    pd.DataFrame(rows).to_csv(H / "group_slopes.csv", index=False)
    pd.DataFrame(predrows).to_csv(H / "predictions.csv", index=False)
    plt.close("all")
