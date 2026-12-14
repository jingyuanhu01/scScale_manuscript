#!/usr/bin/env python3
"""Fit a frozen case-level partial-pooling Michaelis--Menten sensitivity model."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar


FRACTIONS = np.asarray([0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00])


def mm(reads: np.ndarray, log_parameters: np.ndarray) -> np.ndarray:
    u_inf, k_half = np.exp(log_parameters)
    return u_inf * reads / (k_half + reads)


def fit_library(reads: np.ndarray, umi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    initial = np.log([max(float(umi.max()) * 1.2, 1.0), max(float(np.median(reads)), 1.0)])

    def residual(theta: np.ndarray) -> np.ndarray:
        return np.log1p(mm(reads, theta)) - np.log1p(umi)

    result = least_squares(residual, initial, method="trf", max_nfev=10000)
    if not result.success:
        raise ValueError(result.message)
    degrees_freedom = reads.size - 2
    residual_variance = max(float(np.sum(result.fun ** 2) / degrees_freedom), 1e-12)
    covariance = residual_variance * np.linalg.pinv(result.jac.T @ result.jac)
    variances = np.maximum(np.diag(covariance), 1e-12)
    return result.x, variances


def reml(values: np.ndarray, variances: np.ndarray) -> dict[str, float]:
    if values.size < 3:
        raise ValueError("REML requires at least three libraries")

    def objective(tau_squared: float) -> float:
        weights = 1.0 / (variances + tau_squared)
        mean = float(np.sum(weights * values) / np.sum(weights))
        return 0.5 * float(
            np.sum(np.log(variances + tau_squared))
            + np.log(np.sum(weights))
            + np.sum(weights * (values - mean) ** 2)
        )

    upper = max(4.0, 4.0 * float(np.var(values, ddof=1)))
    result = minimize_scalar(objective, bounds=(0.0, upper), method="bounded")
    if not result.success:
        raise ValueError(f"REML optimization failed: {result.message}")
    tau_squared = max(float(result.x), 0.0)
    weights = 1.0 / (variances + tau_squared)
    mean = float(np.sum(weights * values) / np.sum(weights))
    mean_se = math.sqrt(1.0 / float(np.sum(weights)))
    return {
        "mean": mean,
        "mean_se": mean_se,
        "tau_squared": tau_squared,
        "tau": math.sqrt(tau_squared),
        "nll_reml": float(result.fun),
    }


def load_expected_libraries(queue: Path, case: str = "Case3") -> list[str]:
    with queue.open(newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["case"] == case
        ]
    rows.sort(key=lambda row: int(row["queue_order"]))
    libraries = [row["library_id"] for row in rows]
    expected_counts = {"Case1": 6, "Case2": 8, "Case3": 9}
    expected_count = expected_counts.get(case)
    if expected_count is None:
        raise ValueError(f"Unknown case: {case}")
    if len(libraries) != expected_count or len(set(libraries)) != expected_count:
        raise ValueError(
            f"Frozen queue does not contain exactly {expected_count} unique {case} libraries"
        )
    return libraries


def load_curves(
    paths: list[Path], expected: list[str], case: str = "Case3"
) -> dict[str, list[dict[str, str]]]:
    curves: dict[str, list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["case"] != case:
                    raise ValueError(f"Non-{case} row in {path}")
                curves[row["library"]].append(row)
    if set(curves) != set(expected):
        raise ValueError(f"Library set differs from frozen panel: observed={sorted(curves)}")
    for library, rows in curves.items():
        fractions = np.asarray(sorted(float(row["fraction"]) for row in rows))
        if len(rows) != 7 or not np.allclose(fractions, FRACTIONS, atol=1e-12, rtol=0):
            raise ValueError(f"{library} does not contain the seven frozen fractions")
    return curves


def parameter_summary(model: dict[str, float]) -> dict[str, float]:
    lower = math.exp(model["mean"] - 1.96 * model["mean_se"])
    upper = math.exp(model["mean"] + 1.96 * model["mean_se"])
    return {
        "case_estimate": math.exp(model["mean"]),
        "case_95ci_lower": lower,
        "case_95ci_upper": upper,
        "case_log_se": model["mean_se"],
        "between_library_tau_log": model["tau"],
        "between_library_lognormal_cv": math.sqrt(math.expm1(model["tau_squared"])),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("curves", nargs="+", type=Path)
    parser.add_argument("--case", choices=("Case1", "Case2", "Case3"), default="Case3")
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--model-lock", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()

    lock = json.loads(args.model_lock.read_text())
    if lock.get("status") != "frozen_before_remaining_library_results":
        raise ValueError("Case-level model lock is not frozen")
    if lock.get("case") != args.case:
        raise ValueError(f"Model lock case {lock.get('case')} != requested {args.case}")
    expected = load_expected_libraries(args.queue, args.case)
    curves = load_curves(args.curves, expected, args.case)

    estimates: dict[str, np.ndarray] = {}
    variances: dict[str, np.ndarray] = {}
    ordered_rows: dict[str, list[dict[str, str]]] = {}
    for library in expected:
        rows = sorted(curves[library], key=lambda row: float(row["fraction"]))
        reads = np.asarray([float(row["reads_per_cell"]) for row in rows])
        umi = np.asarray([float(row["mean_umi_per_cell"]) for row in rows])
        estimates[library], variances[library] = fit_library(reads, umi)
        ordered_rows[library] = rows

    matrix = np.vstack([estimates[library] for library in expected])
    variance_matrix = np.vstack([variances[library] for library in expected])
    models = [reml(matrix[:, index], variance_matrix[:, index]) for index in range(2)]

    library_rows = []
    for row_index, library in enumerate(expected):
        output = {"case": args.case, "library": library}
        for index, name in enumerate(("u_infinity", "k_half_reads_per_cell")):
            model = models[index]
            shrinkage = model["tau_squared"] / (model["tau_squared"] + variance_matrix[row_index, index])
            blup = model["mean"] + shrinkage * (matrix[row_index, index] - model["mean"])
            output[f"raw_{name}"] = math.exp(matrix[row_index, index])
            output[f"raw_log_{name}_se"] = math.sqrt(variance_matrix[row_index, index])
            output[f"shrinkage_weight_{name}"] = shrinkage
            output[f"pooled_{name}"] = math.exp(blup)
        library_rows.append(output)

    lolo_rows = []
    lolo_summary = []
    for held_index, held_library in enumerate(expected):
        keep = np.arange(len(expected)) != held_index
        held_models = [
            reml(matrix[keep, index], variance_matrix[keep, index]) for index in range(2)
        ]
        held_parameters = np.asarray([model["mean"] for model in held_models])
        errors = []
        for row in ordered_rows[held_library]:
            reads = float(row["reads_per_cell"])
            observed = float(row["mean_umi_per_cell"])
            predicted = float(mm(np.asarray([reads]), held_parameters)[0])
            error = abs(predicted - observed) / max(observed, 1.0)
            errors.append(error)
            lolo_rows.append({
                "case": args.case, "held_out_library": held_library,
                "fraction": row["fraction"], "reads_per_cell": f"{reads:.8f}",
                "observed_mean_umi_per_cell": f"{observed:.8f}",
                "predicted_mean_umi_per_cell": f"{predicted:.8f}",
                "relative_error": f"{error:.8f}",
            })
        lolo_summary.append({
            "held_out_library": held_library,
            "median_relative_error": float(np.quantile(errors, 0.5)),
            "p90_relative_error": float(np.quantile(errors, 0.9)),
        })

    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    library_csv = prefix.with_name(prefix.name + "_libraries.csv")
    lolo_csv = prefix.with_name(prefix.name + "_lolo.csv")
    summary_json = prefix.with_name(prefix.name + "_summary.json")
    with library_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(library_rows[0]))
        writer.writeheader(); writer.writerows(library_rows)
    with lolo_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lolo_rows[0]))
        writer.writeheader(); writer.writerows(lolo_rows)

    all_errors = [float(row["relative_error"]) for row in lolo_rows]
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "case": args.case, "n_libraries": len(expected), "n_anchors_per_library": 7,
        "model": "U_l(R)=Uinf_l*R/(K_l+R)",
        "model_lock": str(args.model_lock.resolve()),
        "u_infinity": parameter_summary(models[0]),
        "k_half_reads_per_cell": parameter_summary(models[1]),
        "observed_library_ranges": {
            "u_infinity_min": float(np.exp(matrix[:, 0]).min()),
            "u_infinity_max": float(np.exp(matrix[:, 0]).max()),
            "k_half_min": float(np.exp(matrix[:, 1]).min()),
            "k_half_max": float(np.exp(matrix[:, 1]).max()),
        },
        "leave_one_library_out": {
            "per_library": lolo_summary,
            "pooled_median_relative_error": float(np.quantile(all_errors, 0.5)),
            "pooled_p90_relative_error": float(np.quantile(all_errors, 0.9)),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
