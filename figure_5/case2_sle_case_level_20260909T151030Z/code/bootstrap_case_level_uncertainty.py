#!/usr/bin/env python3
"""Freeze nonparametric library-bootstrap uncertainty for a fitted case bridge."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from fit_case_level_partial_pooling import fit_library, load_curves, load_expected_libraries, reml


def quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        "p2_5": float(np.quantile(values, 0.025)),
        "median": float(np.quantile(values, 0.5)),
        "p97_5": float(np.quantile(values, 0.975)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("curves", nargs="+", type=Path)
    parser.add_argument("--case", choices=("Case1", "Case2", "Case3"), default="Case3")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--primary-summary", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument("--output-draws", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 1000:
        raise ValueError("At least 1,000 bootstrap replicates are required")

    primary_summary = json.loads(args.primary_summary.read_text())
    if primary_summary.get("case") != args.case:
        raise ValueError("Primary summary case mismatch")
    primary_u_inf = float(primary_summary["u_infinity"]["case_estimate"])
    primary_k = float(primary_summary["k_half_reads_per_cell"]["case_estimate"])
    expected = load_expected_libraries(args.queue, args.case)
    curves = load_curves(args.curves, expected, args.case)
    estimates, variances = [], []
    for library in expected:
        rows = sorted(curves[library], key=lambda row: float(row["fraction"]))
        reads = np.asarray([float(row["reads_per_cell"]) for row in rows])
        umi = np.asarray([float(row["mean_umi_per_cell"]) for row in rows])
        estimate, variance = fit_library(reads, umi)
        estimates.append(estimate); variances.append(variance)
    estimates = np.vstack(estimates)
    variances = np.vstack(variances)
    full_models = [reml(estimates[:, j], variances[:, j]) for j in range(2)]
    recovered = np.exp([model["mean"] for model in full_models])
    if not np.allclose(recovered, [primary_u_inf, primary_k], rtol=1e-8, atol=1e-6):
        raise ValueError(f"Frozen primary mismatch: recovered={recovered}")

    rng = np.random.default_rng(args.seed)
    draws = np.empty((args.replicates, 8), dtype=float)
    for index in range(args.replicates):
        sampled = rng.integers(0, len(expected), size=len(expected))
        models = [reml(estimates[sampled, j], variances[sampled, j]) for j in range(2)]
        log_u, log_k = models[0]["mean"], models[1]["mean"]
        tau_u, tau_k = models[0]["tau"], models[1]["tau"]
        future_log_u = log_u + rng.normal() * tau_u
        future_log_k = log_k + rng.normal() * tau_k
        draws[index] = (
            math.exp(log_u), math.exp(log_k), tau_u, tau_k,
            math.sqrt(math.expm1(tau_u * tau_u)),
            math.sqrt(math.expm1(tau_k * tau_k)),
            math.exp(future_log_u), math.exp(future_log_k),
        )

    fields = [
        "bootstrap_u_infinity", "bootstrap_k_half_reads_per_cell",
        "bootstrap_tau_log_u_infinity", "bootstrap_tau_log_k",
        "bootstrap_lognormal_cv_u_infinity", "bootstrap_lognormal_cv_k",
        "future_library_u_infinity", "future_library_k_half_reads_per_cell",
    ]
    args.output_draws.parent.mkdir(parents=True, exist_ok=True)
    with args.output_draws.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["replicate", *fields])
        for index, row in enumerate(draws, start=1):
            writer.writerow([index, *(f"{value:.12g}" for value in row)])

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case": args.case, "status": "frozen_uncertainty_for_fitted_primary_bridge",
        "primary_bridge": {
            "equation": f"U_{args.case}(R)={primary_u_inf:.12g}*R/({primary_k:.12g}+R)",
            "u_infinity_full_precision": primary_u_inf,
            "k_half_reads_per_cell_full_precision": primary_k,
        },
        "bootstrap": {
            "method": f"nonparametric resampling of all {len(expected)} frozen libraries as paired units; REML refit per replicate",
            "replicates": args.replicates, "seed": args.seed,
            "u_infinity": quantiles(draws[:, 0]),
            "k_half_reads_per_cell": quantiles(draws[:, 1]),
            "tau_log_u_infinity": quantiles(draws[:, 2]),
            "tau_log_k": quantiles(draws[:, 3]),
        },
        "future_library_predictive_parameters": {
            "method": "one lognormal random-effect draw per bootstrap replicate using that replicate's REML mean and tau",
            "u_infinity": quantiles(draws[:, 6]),
            "k_half_reads_per_cell": quantiles(draws[:, 7]),
        },
        "draws_file": str(args.output_draws.resolve()),
    }
    args.output_summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
