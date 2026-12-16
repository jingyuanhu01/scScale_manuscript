"""Fit only the final acquisition law from the retained calibration measurements."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]


def run(work):
    out = Path(work) / "fit"
    out.mkdir(parents=True, exist_ok=True)
    inputs = ROOT / "inputs/model_fitting"
    b = pd.read_csv(inputs / "burnin_estimates.csv")
    b = b[b.group.eq("new_line_new_drug") & b.fit_rounds.eq(10)]
    assert len(b) == 12 and b.burn_id.nunique() == 12 and b.bound.eq("none").all()
    s = round(float(b.s.median()), 2)
    d = pd.read_csv(inputs / "calibration_endpoints.csv")
    assert len(d) == 384 and d.trajectory_id.nunique() == 384
    n = np.arange(80) * 100.0
    kernel = np.log1p(100 / ((n + s) * (n + s + 101))).sum()
    d["target"] = d.gain_from_baseline / kernel
    d["w"] = 1 / d.groupby(["burn_id", "group"]).trajectory_id.transform("size")
    d["line_status"] = np.where(d.group.str.startswith("new_line"), "new", "old")

    def slope(frame, feature, cell=0, strata=("burn_id",)):
        def objective(theta):
            total = 0.0
            for _, g in frame.groupby(list(strata)):
                f = np.exp(
                    -theta * g[feature].to_numpy() / 1000
                    - cell * g.Ncell.to_numpy() / 1000
                )
                w = g.w.to_numpy()
                y = g.target.to_numpy()
                a = max(0, np.sum(w * f * y) / np.sum(w * f * f))
                total += np.sum(w * (a * f - y) ** 2)
            return float(total)

        grid = np.r_[0, np.geomspace(1e-6, 10, 241)]
        scores = np.array([objective(t) for t in grid])
        i = scores.argmin()
        theta = grid[i]
        if 0 < i < len(grid) - 1:
            best = minimize_scalar(
                objective,
                bounds=(grid[i - 1], grid[i + 1]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if best.fun < scores[i]:
                theta = float(best.x)
        return float(theta)

    tc = slope(d[d.group.isin(["new_line_new_drug", "old_line_new_drug"])], "Ncell")
    td = slope(d[d.group.ne("random")], "Ndrug", tc, ("burn_id", "line_status"))
    f = np.exp(-tc * d.Ncell.to_numpy() / 1000 - td * d.Ndrug.to_numpy() / 1000)
    w = d.w.to_numpy()
    y = d.target.to_numpy()
    amplitude = max(0, np.sum(w * f * y) / np.sum(w * f * f))
    d["coverage_prediction"] = amplitude * f * kernel
    q = d[d.group.ne("old_line_old_drug")]
    assert len(q) == 336
    x = q[["similarity_cell", "similarity_drug"]].to_numpy()
    y = (q.gain_from_baseline / q.coverage_prediction).to_numpy()
    w = q.w.to_numpy(copy=True)
    w /= w.sum()
    mu = np.sum(w[:, None] * x, axis=0)
    X = np.c_[np.ones(len(q)), x - mu]

    def residual(beta):
        return np.sqrt(w) * (np.exp(X @ beta) - y)

    def jac(beta):
        return (np.sqrt(w) * np.exp(X @ beta))[:, None] * X

    starts = [[np.log(np.sum(w * y)), 0, 0], [0, 1, -1], [0, -1, 1], [0, 3, -3]]
    fits = [
        least_squares(
            residual, v, jac=jac, max_nfev=10000, ftol=1e-13, xtol=1e-13, gtol=1e-12
        )
        for v in starts
    ]
    best = min(fits, key=lambda z: sum(z.fun**2))
    assert best.success
    beta = best.x.copy()
    beta[0] -= mu @ beta[1:]
    parameters = dict(
        s=s,
        A=float(amplitude),
        theta_cell_per_1000=tc,
        theta_drug_per_1000=td,
        intercept=float(beta[0]),
        beta_cell=float(beta[1]),
        beta_drug=float(beta[2]),
        ridge_lambda=0.0,
    )
    (out / "PARAMETERS.json").write_text(json.dumps(parameters, indent=2) + "\n")
    d["prediction"] = d.coverage_prediction * np.exp(
        beta[0] + beta[1] * d.similarity_cell + beta[2] * d.similarity_drug
    )
    d.to_csv(out / "calibration_predictions.csv", index=False)
    reference = json.loads((ROOT / "model/coefficients.json").read_text())
    (out / "FIT_RECEIPT.json").write_text(
        json.dumps(
            {
                "calibration_trajectories": 384,
                "beta_fit_trajectories": 336,
                "saved_first_ten_increment_fits_used": True,
                "maximum_parameter_difference": max(
                    abs(parameters[k] - reference[k]) for k in parameters
                ),
                "online_design": "Fixed manuscript menu; the final optimizer regenerates the IMS action plan from these parameters.",
            },
            indent=2,
        )
        + "\n"
    )

    from importlib import import_module

    plan = import_module("05_plan").run

    plan(work, parameters)
