"""Final four-start cumulative IMS optimization on the fixed manuscript menu."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from optimizer import Problem, knapsack

ROOT = Path(__file__).resolve().parents[1]


def run(work, parameters):
    c = ROOT / "config"
    out = Path(work) / "fit"
    q = pd.read_csv(c / "conditions.csv")
    cat = pd.read_csv(c / "batch_catalog.csv")
    a = pd.read_csv(c / "batch_allocations.csv")
    features = pd.read_csv(c / "policy_covariates.csv")
    cfg = json.loads((c / "protocol.json").read_text())
    mat = np.zeros((len(cat), len(q)), dtype=np.int64)
    ix = {b: i for i, b in enumerate(cat.batch_id)}
    mat[a.batch_id.map(ix), a.pair_id] = a.cells
    initial = q.pilot_cells.to_numpy().copy()
    available = q.candidate_cells.to_numpy().copy()
    for event in cfg["common_prefix"]:
        initial[event["pair_id"]] += event["cells"]
        available[event["pair_id"]] -= event["cells"]
    sc = features.groupby("line_index").Sc.first().reindex(range(44)).to_numpy()
    sd = features.groupby("drug_index").Sd.first().reindex(range(94)).to_numpy()
    p = parameters
    amplitude = p["A"] * np.exp(
        p["intercept"]
        + p["beta_cell"] * sc[q.line_index]
        + p["beta_drug"] * sd[q.drug_index]
    )
    problem = Problem(
        mat,
        cat.total_cells.to_numpy() // 1000,
        initial,
        available,
        q.line_index,
        q.drug_index,
        amplitude,
        p["s"],
        p["theta_cell_per_1000"],
        p["theta_drug_per_1000"],
    )
    starts = [problem.greedy(496, k, 0) for k in [1, 0, 0.5]]
    _, plans = knapsack(problem.costs, problem.marginals(), 496)
    candidate = plans[496]
    starts.append(candidate if np.isfinite(problem.score(candidate)) else starts[0])
    best = None
    for i, start in enumerate(starts):
        plan, score, accepted = problem.improve(
            start, 496, 202611220 + i, iterations=30000
        )
        if best is None or score > best[1]:
            best = (plan, score)
    counts = initial.copy()
    rows = []
    for action in best[0]:
        delta = mat[action]
        lc = np.bincount(q.line_index, weights=counts, minlength=44)
        dc = np.bincount(q.drug_index, weights=counts, minlength=94)
        kernel = np.log1p(delta / ((counts + p["s"]) * (counts + p["s"] + delta + 1)))
        gain = (
            amplitude
            * np.exp(
                -p["theta_cell_per_1000"] * lc[q.line_index] / 1000
                - p["theta_drug_per_1000"] * dc[q.drug_index] / 1000
            )
            * kernel
        )
        row = cat.iloc[action].to_dict()
        row["predicted_increment"] = float(gain.sum())
        rows.append(row)
        counts += delta
    result = pd.DataFrame(rows)
    assert result.total_cells.sum() == 496000 and np.all(counts - initial <= available)
    result.to_csv(out / "ITERATIVE_PLAN.csv", index=False)
    (out / "PLAN_RECEIPT.json").write_text(
        json.dumps(
            {
                "prefix_cells": 4000,
                "selected_cells": 496000,
                "optimizer": "four starts,30000 proposals each",
                "fixed_menu": True,
                "fixed_pilot_similarity_covariates": True,
                "parameter_sha256": hashlib.sha256(
                    (out / "PARAMETERS.json").read_bytes()
                ).hexdigest(),
                "global_optimum_certified": False,
            },
            indent=2,
        )
        + "\n"
    )
