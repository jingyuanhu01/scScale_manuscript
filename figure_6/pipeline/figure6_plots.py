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


def panel_b(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    H = out
    O = out
    data = pd.read_csv(tables / "full_panel_curves.csv")
    smooth = pd.read_csv(tables / "smoothed_curve_grid.csv")
    methods = [
        ("iterative", "IMS", "#B2182B"),
        ("random", "Random", "#8A8A8A"),
        ("badge", "BADGE", "#4477AA"),
        ("iterpert_fixed", "Frozen ITERPERT", "#228833"),
    ]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.2,
            "axes.titlesize": 14.0,
            "axes.labelsize": 11.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#A4ADB5",
            "axes.linewidth": 0.6,
            "grid.color": "#E7ECF1",
            "grid.linewidth": 0.45,
            "axes.axisbelow": True,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2))
    fig.subplots_adjust(
        left=0.11, right=0.985, bottom=0.16, top=0.97, wspace=0.65, hspace=0.65
    )
    summary = []
    audits = []
    endrows = []
    for row, model in enumerate(["PRnet", "STATE"]):
        for method, label, color in methods:
            qs = [
                data[
                    (data.model == model)
                    & (data.method == method)
                    & (data.seed == seed)
                ].sort_values("added_cells")
                for seed in range(3)
            ]
            union = np.unique(np.concatenate([q.added_cells.to_numpy() for q in qs]))
            grid = np.arange(0, 500001, 1000)
            scores = []
            rmses = []
            rates = []
            for seed, q in enumerate(qs):
                x = q.added_cells.to_numpy()
                y = q.information_nats.to_numpy()
                assert x[0] == 0 and x[-1] == 500000 and (np.diff(x) > 0).all()
                assert np.isfinite(q[["information_nats", "rmse"]]).all().all()
                scores.append(np.interp(union, x, y))
                rmses.append(np.interp(union, x, q.rmse))
                z = smooth[
                    (smooth.model == model)
                    & (smooth.method == method)
                    & (smooth.seed == seed)
                ].sort_values("added_cells")
                assert np.array_equal(z.added_cells, grid)
                derived = []
                for t in grid:
                    d = (x - t) / 50000
                    sel = abs(d) < 1
                    assert sel.sum() >= 5
                    xx = (x[sel] - t) / 1000
                    w = (1 - abs(d[sel]) ** 3) ** 3
                    X = np.c_[np.ones(len(xx)), xx, xx * xx]
                    derived.append(
                        np.linalg.lstsq(
                            X * np.sqrt(w[:, None]), y[sel] * np.sqrt(w), rcond=None
                        )[0][1]
                    )
                assert np.allclose(
                    derived, z.information_derivative, rtol=1e-8, atol=1e-12
                )
                rates.append(np.array(derived) * 10)
                audits.append(
                    dict(
                        model=model,
                        method=method,
                        seed=seed,
                        points=len(q),
                        endpoint=500000,
                        derivative_verified=True,
                    )
                )
                endrows.append(
                    dict(
                        model=model,
                        method=method,
                        seed=seed,
                        information_nats=y[-1],
                        rmse=q.rmse.iloc[-1],
                    )
                )
            for col, metric, xx, values in [
                (0, "information_nats", union, scores),
                (1, "information_nats_per_10000_cells", grid, rates),
                (2, "rmse", union, rmses),
            ]:
                v = np.asarray(values)
                mean = v.mean(0)
                sd = v.std(0, ddof=1)
                visible = xx <= 100000 if col == 1 else np.ones(len(xx), dtype=bool)
                axes[row, col].plot(
                    xx[visible] / 1000,
                    mean[visible],
                    color=color,
                    lw=1.5 if method == "iterative" else 1.1,
                    label=label,
                    zorder=4 if method == "iterative" else 3,
                )
                summary.extend(
                    dict(
                        model=model,
                        method=method,
                        metric=metric,
                        added_cells=int(t),
                        mean=float(m),
                        sd=float(s),
                        n_seeds=3,
                    )
                    for t, m, s in zip(xx, mean, sd)
                )
        for col, ax in enumerate(axes[row]):
            limit, step = (100, 20) if col == 1 else (500, 100)
            ax.set_xlim(0, limit)
            ticks = np.arange(0, limit + 1, step)
            ax.set_xticks(ticks, ["0" if t == 0 else f"{t}k" for t in ticks])
            ax.set_xlabel("Added cells")
            ax.grid(False)
            ax.tick_params(length=2.5, width=0.6, pad=3)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_ylabel(["Information", "Growth rate", "RMSE"][col])
            if col == 0:
                ax.set_ylim(bottom=0)
                ax.text(
                    -0.43,
                    0.5,
                    model,
                    rotation=90,
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    weight="bold",
                    size=14.0,
                )
            if col == 1:
                ax.axhline(0, color="#A4ADB5", lw=0.5)
    axes[0, 0].legend(
        loc="lower right",
        frameon=False,
        fontsize=9.24,
        handlelength=1.7,
        labelspacing=0.23,
    )
    fig.canvas.draw()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(O / ("Figure6_B." + ext), dpi=400, facecolor="white")
    fig.savefig(O / "preview.png", dpi=160, facecolor="white")
    plt.close(fig)
    pd.DataFrame(summary).to_csv(O / "plotted_mean_sd.csv", index=False)
    pd.DataFrame(endrows).to_csv(O / "endpoints.csv", index=False)
    plt.close("all")


def panel_c(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    H = out
    O = out
    c = pd.read_csv(root / "config/conditions.csv")
    s = json.loads((root / "config/SPLIT_MANIFEST.json").read_text())
    first = pd.read_csv(tables / "first_acquisitions.csv")
    pilot_lines = set(s["pilot_treated_lines"])
    pilot_drugs = set(s["pilot_treated_drugs"])
    shown = c[c.identity_training_allowed].copy()
    lines = sorted(
        shown.cell_name.unique(), key=lambda x: (x not in pilot_lines, x.casefold())
    )
    drugs = sorted(
        shown.drug.unique(), key=lambda x: (x not in pilot_drugs, x.casefold())
    )
    assert len(lines) == 34 and len(drugs) == 83 and c.eligible.sum() == 2545
    nl, nd = len(lines), len(drugs)
    li = {v: i for i, v in enumerate(lines)}
    di = {v: i for i, v in enumerate(drugs)}
    base = np.zeros((nd, nl))
    grid = np.full((nd, nl), np.nan)
    for r in shown.itertuples():
        base[di[r.drug], li[r.cell_name]] = (
            2 if r.pilot_cells > 0 else 1 if r.eligible else 0
        )
    for r in first.itertuples():
        grid[di[r.drug], li[r.cell_name]] = r.added_cells / 1000
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(13.5, 23.0))
    ax = fig.add_axes([0.43, 0.17, 0.52, 0.78])
    palette = ["#FFFFFF", "#E4E7EA", "#DF8278", "#DDD4EA"]
    ax.imshow(
        base,
        cmap=ListedColormap(palette),
        vmin=0,
        vmax=3,
        aspect="auto",
        interpolation="nearest",
    )
    im = ax.imshow(
        np.ma.masked_invalid(grid),
        cmap="viridis",
        vmin=0,
        vmax=500,
        aspect="auto",
        interpolation="nearest",
    )
    ax.set_xticks(range(nl), lines, rotation=90, fontsize=14.0)
    ax.set_yticks(range(nd), drugs, fontsize=14.0)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(np.arange(-0.5, nl, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nd, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.22)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for pos in [len(pilot_lines) - 0.5]:
        ax.axvline(pos, color="#555555", lw=0.65)
    for pos in [len(pilot_drugs) - 0.5]:
        ax.axhline(pos, color="#555555", lw=0.65)
    early = pd.read_csv(root / "results/virtual_cell/panel_C/first_five_batches.csv")
    assert set(early["round"]) == {1, 2, 3, 4, 5}
    for pair, rows in early.groupby("pair_id"):
        r = rows.iloc[0]
        x, y = li[r.cell_name], di[r.drug]
        ax.add_patch(
            Rectangle(
                (x - 0.47, y - 0.47),
                0.94,
                0.94,
                fill=False,
                edgecolor="#FFC857",
                lw=1,
                zorder=5,
            )
        )
        label = ",".join(str(int(v)) for v in sorted(rows["round"].unique()))
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color="white",
            weight="bold",
            fontsize=11.2,
            zorder=6,
        )
    for lo, hi, label in [
        (0, len(pilot_lines), "Pilot"),
        (len(pilot_lines), nl, "New cell lines"),
    ]:
        color = "#C74B43" if label == "Pilot" else "#555555"
        ax.plot(
            [(lo + 0.1) / nl, (hi - 0.1) / nl],
            [1.009, 1.009],
            transform=ax.transAxes,
            color=color,
            lw=0.65,
            clip_on=False,
        )
        ax.text(
            (lo + hi) / (2 * nl),
            1.016,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=28.0,
            color="#C74B43" if label == "Pilot" else "black",
        )
    for lo, hi, label in [
        (0, len(pilot_drugs), "Pilot drugs"),
        (len(pilot_drugs), nd, "New drugs"),
    ]:
        color = "#C74B43" if label == "Pilot drugs" else "#555555"
        ax.plot(
            [1.009, 1.009],
            [1 - (lo + 0.1) / nd, 1 - (hi - 0.1) / nd],
            transform=ax.transAxes,
            color=color,
            lw=0.65,
            clip_on=False,
        )
        ax.text(
            1.02,
            1 - (lo + hi) / (2 * nd),
            label,
            transform=ax.transAxes,
            rotation=90,
            ha="left",
            va="center",
            fontsize=28.0,
            color="#C74B43" if label == "Pilot drugs" else "black",
        )
    cax = fig.add_axes([0.43, 0.095, 0.52, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(
        [0, 100, 200, 300, 400, 500],
        labels=["0", "100k", "200k", "300k", "400k", "500k"],
    )
    cb.set_label("Added cells at first acquisition", labelpad=8, fontsize=28.0)
    cb.ax.tick_params(labelsize=28.0)
    cb.outline.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in [*ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]:
        bb = t.get_window_extent(renderer)
        assert (
            bb.x0 >= 0
            and bb.y0 >= 0
            and bb.x1 <= fig.bbox.width
            and bb.y1 <= fig.bbox.height
        ), t.get_text()
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            O / ("Figure6_C." + ext),
            dpi=300,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.12,
        )
    fig.savefig(
        O / "preview.png",
        dpi=110,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)
    plt.close("all")


def panel_f(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    H = out
    O = out
    stats = pd.read_csv(tables / "threshold_mean_sd.csv")
    methods = [
        ("iterative", "IMS", "#0072B2"),
        ("random", "Random", "#777777"),
        ("badge", "BADGE", "#E69F00"),
        ("iterpert_fixed", "Frozen ITERPERT", "#009E73"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(5.61, 3.8), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.38, top=0.88, wspace=0.30)
    ymax = float((stats["mean"] + stats["std"]).max() / 1000) * 1.12
    for ax, model in zip(axes, ["PRnet", "STATE"]):
        for i, (method, label, color) in enumerate(methods):
            r = stats[(stats.model == model) & (stats.method == method)].iloc[0]
            ax.bar(i, r["mean"] / 1000, width=0.68, color=color)
            ax.errorbar(
                i,
                r["mean"] / 1000,
                yerr=r["std"] / 1000,
                fmt="none",
                ecolor="#46515A",
                capsize=3,
                lw=1,
            )
        ax.set_title(model, fontsize=16.8)
        ax.set_xticks(
            range(4), [m[1] for m in methods], rotation=45, ha="right", fontsize=12.6
        )
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.6, 3.6)
        ticks = np.arange(0, ymax, 50000 / 1000)
        ax.set_yticks(ticks, [f"{v:g}k" if v else "0" for v in ticks])
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Added cells required", fontsize=15.4)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(O / f"Figure6_F.{ext}", dpi=400, facecolor="white")
    fig.savefig(O / "preview.png", dpi=180, facecolor="white")
    plt.close(fig)
    plt.close("all")


def panel_g(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    H = out
    O = out
    stats = pd.read_csv(tables / "deg_mean_sd.csv")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#A4ADB5",
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(5.61, 3))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.23, top=0.81)
    styles = [
        ("iterative", "IMS", "#0072B2"),
        ("badge", "BADGE", "#E69F00"),
        ("iterpert_fixed", "Frozen ITERPERT", "#009E73"),
    ]
    for i, (m, label, color) in enumerate(styles):
        a = stats[stats.method == m].sort_values("added_cells")
        xx = np.arange(5) + (i - 1) * 0.23
        ax.bar(xx, a["mean"], width=0.21, color=color)
        ax.errorbar(
            xx,
            a["mean"],
            yerr=a.sample_SD,
            fmt="none",
            ecolor="#46515A",
            capsize=2,
            lw=0.8,
        )
    ax.axhline(0, color="#777777", lw=0.65)
    ax.set_xticks(range(5), ["100k", "200k", "300k", "400k", "500k"])
    ax.set_xlabel("Added cells", fontsize=17.5)
    ax.set_ylabel("DEG precision\n− Random", fontsize=17.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:.1f}%"))
    fig.legend(
        handles=[Patch(facecolor=c, label=l) for m, l, c in styles],
        loc="upper center",
        bbox_to_anchor=(0.57, 0.99),
        ncol=3,
        frameon=False,
        fontsize=12.6,
        handlelength=1.2,
        columnspacing=1,
    )
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(O / f"Figure6_G.{ext}", dpi=400, facecolor="white")
    fig.savefig(O / "preview.png", dpi=180, facecolor="white")
    plt.close(fig)
    plt.close("all")


def panel_h(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    H = out
    O = out
    data = pd.read_csv(root / "results/virtual_cell/panel_H/plotted_rmse.csv")
    lines = pd.read_csv(
        root / "results/virtual_cell/panel_H/row_order.csv"
    ).cell_line.tolist()
    drugs = pd.read_csv(
        root / "results/virtual_cell/panel_H/column_order.csv"
    ).drug.tolist()
    grids = [
        data[data.added_cells.eq(b)]
        .pivot(index="drug", columns="cell_line", values="rmse_mean")
        .reindex(index=drugs, columns=lines)
        .to_numpy()
        for b in [100000, 200000, 500000]
    ]
    vmax = float(np.ceil(max(g.max() for g in grids) * 20) / 20)
    assert vmax > 0
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15.4,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 7.0))
    fig.subplots_adjust(left=0.18, right=0.86, bottom=0.48, top=0.83, wspace=0.22)
    for i, (ax, grid, title) in enumerate(
        zip(axes, grids, ["100k added cells", "200k added cells", "500k added cells"])
    ):
        im = ax.imshow(
            grid.T,
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            aspect="equal",
            interpolation="nearest",
        )
        ax.axvline(9.5, color="#D34E4E", lw=0.8)
        ax.axhline(9.5, color="#D34E4E", lw=0.8)
        ax.set_title(title, fontsize=16.8, pad=28)
        ax.set_xticks(range(20), drugs, rotation=90, ha="center", fontsize=9.1)
        ax.set_yticks(range(20), lines if i == 0 else [""] * 20, fontsize=9.8)
        ax.tick_params(length=0, pad=3)
        for x, label in [(0.25, "Seen"), (0.75, "Unseen")]:
            ax.text(
                x,
                1.025,
                label,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=11.2,
            )
        if i == 2:
            ax.text(
                1.06,
                0.75,
                "Seen\ncell lines",
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=12.6,
            )
            ax.text(
                1.06,
                0.25,
                "Unseen\ncell lines",
                transform=ax.transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontsize=12.6,
            )
        for sp in ax.spines.values():
            sp.set_visible(False)
    cax = fig.add_axes([0.93, 0.42, 0.012, 0.40])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("RMSE", fontsize=15.4, labelpad=8)
    cb.ax.tick_params(labelsize=12.6, length=2)
    cb.outline.set_visible(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in [*axes, cb.ax]:
        for t in [
            ax.title,
            ax.xaxis.label,
            ax.yaxis.label,
            *ax.get_xticklabels(),
            *ax.get_yticklabels(),
            *ax.texts,
        ]:
            if not t.get_visible() or not t.get_text():
                continue
            bb = t.get_window_extent(renderer)
            assert (
                bb.x0 >= 0
                and bb.y0 >= 0
                and bb.x1 <= fig.bbox.width
                and bb.y1 <= fig.bbox.height
            ), t.get_text()
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(O / f"Figure6_H.{ext}", dpi=400, facecolor="white")
    fig.savefig(O / "preview.png", dpi=180, facecolor="white")
    plt.close(fig)
    plt.close("all")


def panel_a(root, tables, out):
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    ax.text(5, 9.65, "Fixed cell budget", ha="center", weight="bold", fontsize=21.0)
    for row in range(4):
        for col in range(6):
            color = (
                "#7DB794"
                if row < 2 and col < 2
                else "#EDA346" if (row, col) in [(2, 3), (3, 5)] else "#DDE3E7"
            )
            ax.add_patch(
                Rectangle(
                    (1.7 + col, 5.8 + row * 0.65),
                    0.93,
                    0.60,
                    facecolor=color,
                    edgecolor="#54616D",
                    lw=0.8,
                )
            )
    ax.text(4.6, 5.35, "Cell lines × drugs", ha="center", fontsize=16.8)
    for xy, text, color in [
        ((0.3, 2.9), "Pilot training\n153,338 cells", "#DCEADF"),
        ((3.8, 2.9), "Virtual-cell\nmodel", "#DEEAF4"),
        ((7.3, 2.9), "Predicted\nexpression", "#E7EEF3"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                xy,
                2.3,
                1.3,
                boxstyle="round,pad=.12",
                facecolor=color,
                edgecolor="#607080",
            )
        )
        ax.text(xy[0] + 1.15, xy[1] + 0.65, text, ha="center", va="center", fontsize=14.0)
    for start, end in [
        ((2.65, 3.55), (3.65, 3.55)),
        ((6.25, 3.55), (7.15, 3.55)),
        ((5, 5.65), (4.95, 4.35)),
    ]:
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=13, color="#566575", lw=1.4
            )
        )
    ax.text(8.2, 5.0, "Select batch", ha="center", fontsize=14.0, color="#A65327")
    ax.add_patch(
        FancyArrowPatch(
            (8.45, 4.3),
            (7.8, 6.4),
            connectionstyle="arc3,rad=.45",
            arrowstyle="-|>",
            mutation_scale=13,
            color="#A65327",
            lw=1.4,
        )
    )
    ax.text(
        5,
        1.7,
        "Acquire selected cells → update model → repeat",
        ha="center",
        fontsize=15.4,
    )
    ax.text(5, 0.85, "500,000 acquired cells", ha="center", weight="bold", fontsize=16.8)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            out / f"Figure6_A.{ext}", dpi=220, facecolor="white", bbox_inches="tight"
        )
    plt.close(fig)


def panel_d(root, tables, out):
    plot_groups(tables, out, "gain", "D")


def panel_e(root, tables, out):
    plot_groups(tables, out, "rmse", "E")


def plot_groups(tables, out, metric, letter):
    groups = [
        ("oldxold", "Pilot-treated line + pilot drug", "#4477AA"),
        ("oldxnew", "Pilot-treated line + non-pilot drug", "#228833"),
        ("newxold", "Non-pilot-treated line + pilot drug", "#CCBB44"),
        ("newxnew", "Non-pilot-treated line + non-pilot drug", "#AA66AA"),
    ]
    if letter == "D":
        colors = ["#5F91B7", "#78B8C4", "#D9B65F", "#CB8B7C"]
        groups = [(key, label, color) for (key, label, _), color in zip(groups, colors)]
    total_color = "#333333" if letter == "D" else "#B2182B"
    total_width = 1.2 if letter == "D" else 1.6
    a = pd.read_csv(tables / "pilot_group_means.csv")
    t = a.pivot(index="added_cells", columns="group", values=metric)
    x = t.index.to_numpy() / 1000
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 14, "savefig.bbox": "tight"})
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    plt.rcParams.update(
        {
            "font.size": 16.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(5.61, 3))
    fig.subplots_adjust(left=0.22, right=0.96, bottom=0.29, top=0.97)
    positive = np.zeros(len(x))
    negative = positive.copy()
    for key, label, color in groups:
        y = t[key].to_numpy()
        if metric == "gain":
            pos = np.maximum(y, 0)
            neg = np.minimum(y, 0)
            ax.fill_between(x, positive, positive + pos, color=color, lw=0)
            ax.fill_between(x, negative, negative + neg, color=color, lw=0)
            positive += pos
            negative += neg
        else:
            ax.plot(x, y, color=color, lw=1.2)
    ax.plot(x, t.total, color=total_color, lw=total_width, zorder=5)
    if metric == "gain":
        assert np.allclose(t[[g[0] for g in groups]].sum(axis=1), t.total, atol=1e-12)
        ax.axhline(0, color="#999999", lw=0.6)
    else:
        ax.set_ylim(bottom=0)
    ax.set(
        xlim=(0, 500),
        xlabel="Added cells",
        ylabel="Information gain" if metric == "gain" else "RMSE",
    )
    ax.set_xticks(range(0, 501, 100), ["0", "100k", "200k", "300k", "400k", "500k"])
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"Figure6_{letter}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    fig = plt.figure(figsize=(5.61, 1.65))
    handles = [Patch(facecolor=c, label=l) for k, l, c in groups] + [
        Line2D([0], [0], color=total_color, lw=total_width, label="Total")
    ]
    fig.legend(handles=handles, loc="center", ncol=1, frameon=False,
               fontsize=12.6, labelspacing=0.15)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"Legend_{letter}.{ext}", dpi=220, facecolor="white")
    plt.close(fig)


def acquisition(root, tables, out):
    d = pd.read_csv(root / "results/acquisition/plotted_curves.csv")
    # Source table already contains the documented interpolation and seed aggregation.
    needed = {"model", "method", "metric", "added_cells", "mean"}
    if not needed <= set(d):
        raise ValueError(
            "Unexpected acquisition plotting table columns: " + str(list(d))
        )
    styles = [
        ("iterative", "IMS", "#0072B2"),
        ("random", "Random", "#777777"),
        ("badge", "BADGE", "#E69F00"),
        ("iterpert_fixed", "Frozen ITERPERT", "#009E73"),
    ]
    for name, metrics in [
        ("Acquisition_information_coverage", ["information_nats", "observed_pairs"]),
        ("Acquisition_total_gain_RMSE", ["total_gain_nats", "rmse"]),
        ("Acquisition_mean_gain_RMSE", ["gain_nats", "rmse"]),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
        for row, model in enumerate(["PRnet", "STATE"]):
            for col, metric in enumerate(metrics):
                ax = axes[row, col]
                for method, label, color in styles:
                    q = d[
                        (d.model == model) & (d.method == method) & (d.metric == metric)
                    ].sort_values("added_cells")
                    assert len(q) > 0
                    ax.plot(q.added_cells / 1000, q["mean"], color=color, label=label)
                ax.set(
                    title=model,
                    xlabel="Added cells (thousands)",
                    ylabel=metric.replace("_", " "),
                )
                ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(frameon=False)
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(out / f"{name}.{ext}", dpi=220)
        plt.close(fig)
