"""Regenerate figure summaries from preserved per-run numerical outputs."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    r = ROOT / "results"
    curves = pd.read_csv(r / "source_tables/online_curves.csv")
    d = curves[curves.group.eq("all")].copy()
    assert (
        d.groupby(["model", "method", "seed"]).ngroups == 24 and d.pairs.eq(4136).all()
    )
    assert not d.duplicated(["model", "method", "seed", "added_cells"]).any()
    smooth = []
    thresholds = []
    for (model, method, seed), g in d.groupby(["model", "method", "seed"]):
        g = g.sort_values("added_cells")
        x = g.added_cells.to_numpy()
        y = g.information_nats.to_numpy()
        assert x[0] == 0 and x[-1] == 500000 and np.all(np.diff(x) > 0)
        for t in range(0, 500001, 1000):
            distance = (x - t) / 50000
            keep = abs(distance) < 1
            assert keep.sum() >= 5
            xx = (x[keep] - t) / 1000
            w = (1 - abs(distance[keep]) ** 3) ** 3
            design = np.c_[np.ones(len(xx)), xx, xx * xx]
            coef = np.linalg.lstsq(
                design * np.sqrt(w[:, None]), y[keep] * np.sqrt(w), rcond=None
            )[0]
            smooth.append(
                dict(
                    model=model,
                    method=method,
                    seed=seed,
                    added_cells=t,
                    information_derivative=coef[1],
                )
            )
        hits = np.flatnonzero(y >= 0.1)
        assert len(hits) > 0 and hits[0] > 0
        j = hits[0]
        thresholds.append(
            dict(
                model=model,
                method=method,
                seed=seed,
                required_added_cells=int(x[j]),
                previous_added_cells=int(x[j - 1]),
                score=y[j],
                previous_score=y[j - 1],
                final_score=y[-1],
            )
        )
    d.to_csv(out / "full_panel_curves.csv", index=False)
    pd.DataFrame(smooth).to_csv(out / "smoothed_curve_grid.csv", index=False)
    t = pd.DataFrame(thresholds)
    t.to_csv(out / "threshold_crossings.csv", index=False)
    t.groupby(["model", "method"]).required_added_cells.agg(
        ["mean", "std", "count"]
    ).reset_index().to_csv(out / "threshold_mean_sd.csv", index=False)
    a = pd.read_csv(r / "virtual_cell/panel_C/all_acquisitions.csv")
    assert a.cells.sum() == 500000
    a.sort_values("added_cells").drop_duplicates("pair_id").to_csv(
        out / "first_acquisitions.csv", index=False
    )
    # Preserve the exact common-finite-pair Mann-Whitney comparison, not Welch/top-k diagnostics.
    pairs = pd.read_csv(r / "virtual_cell/panel_G/paired_conditions.csv")
    assert np.allclose(
        pairs.delta_precision_pp, 100 * (pairs.precision - pairs.random_precision)
    )
    seedmeans = (
        pairs.groupby(["seed", "method", "added_cells"])
        .delta_precision_pp.mean()
        .reset_index()
    )
    seedmeans.to_csv(out / "deg_seed_means.csv", index=False)
    seedmeans.groupby(["method", "added_cells"]).delta_precision_pp.agg(
        mean="mean", sample_SD="std", n="count"
    ).reset_index().to_csv(out / "deg_mean_sd.csv", index=False)
    groups = pd.read_csv(r / "virtual_cell/panel_D/per_seed_group_curves.csv")
    groups.groupby(["added_cells", "group"])[
        ["gain", "rmse"]
    ].mean().reset_index().to_csv(out / "pilot_group_means.csv", index=False)
    # Numerical equivalence checks against the saved final summaries.
    checks = {}
    for generated, reference, keys, values in [
        (
            "threshold_mean_sd.csv",
            "virtual_cell/panel_F/mean_sd.csv",
            ["model", "method"],
            ["mean", "std"],
        ),
        (
            "deg_mean_sd.csv",
            "virtual_cell/panel_G/mean_sd.csv",
            ["method", "added_cells"],
            ["mean", "sample_SD"],
        ),
    ]:
        got = pd.read_csv(out / generated).set_index(keys).sort_index()
        expected = pd.read_csv(r / reference).set_index(keys).sort_index()
        assert got.index.equals(expected.index)
        difference = float(
            np.max(np.abs(got[values].to_numpy() - expected[values].to_numpy()))
        )
        assert np.allclose(got[values], expected[values], atol=1e-10, rtol=1e-10)
        checks[generated] = difference
    files = [
        r / "source_tables/online_curves.csv",
        r / "virtual_cell/panel_C/all_acquisitions.csv",
        r / "virtual_cell/panel_G/paired_conditions.csv",
        r / "virtual_cell/panel_D/per_seed_group_curves.csv",
    ]
    (out / "SUMMARY_RECEIPT.json").write_text(
        json.dumps(
            {
                "inputs": {
                    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in files
                },
                "maximum_summary_differences": checks,
                "new_model_training": False,
                "new_model_inference": False,
            },
            indent=2,
        )
        + "\n"
    )
    return out
