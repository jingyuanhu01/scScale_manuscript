"""Single-start cumulative IMS optimization on the fixed manuscript menu."""

from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from optimizer import Problem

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
    assert cfg["common_prefix"] == [] and cfg["policy_plan_cells"] == 500000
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
    # Replay the selected Figure 6 search (see README for selection history).
    search_seed = 202611223
    iterations = 30_000
    start = problem.greedy(500, power=1, seed=0)
    plan, score, accepted = problem.improve(
        start, 500, search_seed, iterations=iterations
    )
    counts = initial.copy()
    rows = []
    for action in plan:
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
    assert result.total_cells.sum() == 500000 and np.all(counts - initial <= available)
    result.to_csv(out / "ITERATIVE_PLAN.csv", index=False)
    (out / "PLAN_RECEIPT.json").write_text(
        json.dumps(
            {
                "prefix_cells": 0,
                "selected_cells": 500000,
                "optimizer": "greedy gain per cell followed by local search",
                "greedy_seed": 0,
                "search_seed": search_seed,
                "iterations": iterations,
                "accepted_changes": int(accepted),
                "predicted_gain": float(score),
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
