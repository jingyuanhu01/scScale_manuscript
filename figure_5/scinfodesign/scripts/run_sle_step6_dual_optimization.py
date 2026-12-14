#!/usr/bin/env python3
"""Step 6: frozen dual optimization for the SLE disease application.

This step consumes only frozen Step-2 metadata, Step-3 bases, Step-4 q(U)
laws, and Step-5 donor-aware disease-MI contracts.  It never opens the H5AD.

Problem I minimizes M*S*U subject to one Global and every Local RI threshold.
Problem II maximizes the worst of those four RI values at fixed M*S*U.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as la
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar

from run_sle_step4_q_depth_law import predict_model, stable_hash
from run_sle_step5_disease_mi import local_count_support, rmt_recovery
from sle_pilot_crossfit import select_target


SEED = 20260821
M_TARGET = 178
U_MIN = 250.0
U_MAX = 2657.864501424501
S_NUMERICAL_MAX = 1_000_000

TAU_G_GRID = (0.65, 0.70, 0.75, 0.80, 0.90)
TAU_L_GRID = (0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
BUDGET_PER_DONOR_MILLION = (0.25, 0.50, 1.00, 2.00, 3.00, 5.00, 7.50, 10.00)

MODE_FILES = {
    "global": "FROZEN_GLOBAL_RMT_BASIS.npz",
    "local_T4_naive": "FROZEN_LOCAL_T4_NAIVE_RMT_BASIS.npz",
    "local_CytoT_GZMHplus": "FROZEN_LOCAL_CYTOT_GZMHPLUS_RMT_BASIS.npz",
    "local_cM": "FROZEN_LOCAL_CM_RMT_BASIS.npz",
}
LOCAL_MODES = ("local_T4_naive", "local_CytoT_GZMHplus", "local_cM")
DISPLAY = {
    "global": "Global",
    "local_T4_naive": "Local naive CD4 T",
    "local_CytoT_GZMHplus": "Local GZMH+ CD8 T",
    "local_cM": "Local classical monocyte",
}
SUPPORT_S = np.asarray(
    [
        1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 450, 600,
        800, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000,
        50000, 100000, 250000, 500000, 1000000,
    ],
    dtype=int,
)


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def attenuated_rho(contract: dict[str, object], recovery: np.ndarray) -> float:
    recovery = np.clip(np.asarray(recovery, dtype=float), 0.0, 1.0)
    root = np.sqrt(recovery)
    g = np.asarray(contract["g_shrunk"], dtype=float)
    covariance = np.asarray(contract["G"], dtype=float)
    ridge = float(contract["ridge"])
    observed_covariance = (
        root[:, None] * covariance * root[None, :]
        + np.diag(1.0 - recovery)
        + ridge * np.eye(len(recovery))
    )
    observed_crosscovariance = root * g
    rho = float(
        observed_crosscovariance
        @ la.solve(
            observed_covariance,
            observed_crosscovariance,
            assume_a="pos",
            check_finite=False,
        )
    )
    return min(max(rho, 0.0), float(contract["rho_infinity"]))


class ContinuousRIEvaluator:
    """Continuous in U and smooth/interpolated in integer cells per donor."""

    def __init__(
        self,
        manifest_path: Path,
        step3_dir: Path,
        step4_dir: Path,
        step5_dir: Path,
        target_scope: str = "heldout",
    ) -> None:
        manifest = pd.read_csv(manifest_path, dtype={"donor_id": str})
        self.pilot = (
            manifest.loc[manifest["role"] == "pilot"]
            .copy()
            .sort_values("donor_id")
            .reset_index(drop=True)
        )
        self.target = select_target(manifest, target_scope)
        self.target_scope = target_scope
        self.target_m = len(self.target)
        if len(self.pilot) != 78:
            raise RuntimeError("Step-2 pilot/target metadata contract failed")

        donor_counts = pd.read_csv(
            step5_dir / "PILOT_DONOR_CELL_SUPPORT.csv", dtype={"donor_id": str}
        )
        self.pilot = self.pilot.merge(
            donor_counts, on="donor_id", how="left", validate="one_to_one"
        )
        summaries = pd.read_csv(
            step5_dir / "PILOT_DONOR_FACTOR_SUMMARIES.csv",
            dtype={"donor_id": str, "factor_id": str},
        )
        q_table = pd.read_csv(step4_dir / "Q_MODEL_PARAMETERS.csv")
        q_table = q_table.loc[q_table["downstream_eligible"].astype(bool)].copy()
        self.q_model = {
            (row.mode, row.factor_id): json.loads(row.parameters_json)
            for row in q_table.itertuples(index=False)
        }

        self.contracts: dict[str, dict[str, object]] = {}
        self.mode_spec: dict[str, dict[str, object]] = {}
        self.within_by_donor: dict[str, np.ndarray] = {}
        for mode, basis_file in MODE_FILES.items():
            contract_file = step5_dir / f"DISEASE_MI_CONTRACT_{mode.upper()}.npz"
            payload = np.load(contract_file, allow_pickle=True)
            coordinate_ids = payload["coordinate_ids"].astype(str)
            factor_ids = coordinate_ids if mode == "global" else coordinate_ids[1:]
            contract = {
                "coordinate_ids": coordinate_ids,
                "G": payload["G"].astype(float),
                "g_shrunk": payload["g_shrunk"].astype(float),
                "ridge": float(payload["ridge"][0]),
                "rho_infinity": float(payload["rho_infinity"][0]),
                "I_infinity": float(payload["I_infinity"][0]),
                "between": payload["factor_between_variance"].astype(float),
                "within": payload["factor_within_variance"].astype(float),
            }
            self.contracts[mode] = contract

            basis = np.load(step3_dir / basis_file, allow_pickle=True)
            self.mode_spec[mode] = {
                "factor_ids": factor_ids,
                "p": int(len(basis["features"])),
                "batch_rank": int(basis["batch_rank"][0]),
            }
            expected = {(mode, factor) for factor in factor_ids}
            if not expected.issubset(self.q_model):
                raise RuntimeError(f"missing q model for {mode}")

            frame = summaries.loc[summaries["mode"] == mode]
            pivot = frame.pivot(
                index="donor_id", columns="factor_id", values="within_cell_variance"
            ).reindex(index=self.pilot["donor_id"], columns=factor_ids)
            if pivot.isna().any().any():
                raise RuntimeError(f"incomplete donor-factor variance table for {mode}")
            self.within_by_donor[mode] = pivot.to_numpy(float)
            if mode != "global":
                fractions = self.pilot[f"fraction_{mode}"].to_numpy(float)
                contract["abundance_between"] = float(np.var(fractions, ddof=1))
                contract["abundance_binomial"] = float(np.mean(fractions * (1.0 - fractions)))

        self.support_rows: list[dict[str, object]] = []
        self.support_models: dict[str, dict[str, object]] = {}
        self._build_support_models()

    def _build_support_models(self) -> None:
        """Recreate the frozen q10 local-count model, then interpolate in log S."""
        log_s = np.log(SUPPORT_S.astype(float))
        for mode in LOCAL_MODES:
            n_values = []
            coverage_values = []
            noise_values = []
            contract = self.contracts[mode]
            for s in SUPPORT_S:
                support = local_count_support(
                    mode,
                    int(s),
                    self.pilot,
                    self.target,
                    self.within_by_donor[mode],
                    np.asarray(contract["between"]),
                    SEED + stable_hash(f"{mode}|S={int(s)}") % 1000000,
                )
                n_values.append(float(support["N_q10"]))
                coverage_values.append(float(support["coverage_q10"]))
                noise = np.asarray(support["noise_q90"], dtype=float)
                noise_values.append(noise)
                row = {
                    "mode": mode,
                    "S": int(s),
                    "N_q10_raw": float(support["N_q10"]),
                    "coverage_q10_raw": float(support["coverage_q10"]),
                }
                for factor, value in zip(self.mode_spec[mode]["factor_ids"], noise):
                    row[f"noise_q90_{factor}"] = float(value)
                self.support_rows.append(row)

            n_values = np.maximum.accumulate(np.asarray(n_values, dtype=float))
            coverage_values = np.maximum.accumulate(np.asarray(coverage_values, dtype=float))
            coverage_values = np.clip(coverage_values, 0.0, 1.0)
            noise_values = np.asarray(noise_values, dtype=float)
            noise_values = np.where(np.isfinite(noise_values), noise_values, 1e12)
            noise_values = np.minimum.accumulate(noise_values, axis=0)
            noise_values = np.maximum(noise_values, 1e-15)
            self.support_models[mode] = {
                "N": PchipInterpolator(log_s, n_values, extrapolate=False),
                "coverage": PchipInterpolator(log_s, coverage_values, extrapolate=False),
                "log_noise": [
                    PchipInterpolator(log_s, np.log(noise_values[:, j]), extrapolate=False)
                    for j in range(noise_values.shape[1])
                ],
            }

    def support(self, mode: str, s: float) -> tuple[float, float, np.ndarray]:
        x = float(np.log(np.clip(s, SUPPORT_S[0], SUPPORT_S[-1])))
        model = self.support_models[mode]
        n = max(float(model["N"](x)), 0.0)
        coverage = float(np.clip(model["coverage"](x), 0.0, 1.0))
        noise = np.asarray([math.exp(float(f(x))) for f in model["log_noise"]])
        return n, coverage, noise

    def q(self, mode: str, u: float) -> np.ndarray:
        return np.asarray(
            [
                predict_model(
                    self.q_model[(mode, factor)], np.asarray([float(u)])
                )[0]
                for factor in self.mode_spec[mode]["factor_ids"]
            ],
            dtype=float,
        )

    @lru_cache(maxsize=200000)
    def ri(self, mode: str, s_key: float, u_key: float) -> float:
        s = float(s_key)
        u = float(u_key)
        spec = self.mode_spec[mode]
        contract = self.contracts[mode]
        q = self.q(mode, u)
        if mode == "global":
            n_total = self.target_m * s
            coverage = 1.0
            noise = np.asarray(contract["within"]) / s
        else:
            n_total, coverage, noise = self.support(mode, s)
        n_effective = max(float(n_total), float(spec["batch_rank"] + 1))
        c = float(spec["p"]) / (n_effective - float(spec["batch_rank"]))
        loading = rmt_recovery(q, c)
        mean_reliability = np.asarray(contract["between"]) / (
            np.asarray(contract["between"]) + noise
        )
        mean_reliability *= coverage
        factor_recovery = np.clip(loading * mean_reliability, 0.0, 1.0)
        if mode == "global":
            recovery = factor_recovery
        else:
            abundance = float(contract["abundance_between"]) / (
                float(contract["abundance_between"])
                + float(contract["abundance_binomial"]) / s
            )
            recovery = np.concatenate([[abundance], factor_recovery])
        rho = attenuated_rho(contract, recovery)
        information = -0.5 * math.log1p(-rho)
        return float(information / float(contract["I_infinity"]))

    def ri_vector(self, s: float, u: float) -> dict[str, float]:
        s_key = round(float(s), 8)
        u_key = round(float(u), 8)
        return {mode: self.ri(mode, s_key, u_key) for mode in MODE_FILES}

    def asymptotic_ri(self, mode: str, u: float) -> float:
        contract = self.contracts[mode]
        q = self.q(mode, u)
        loading = q / (q + 1.0)
        recovery = loading if mode == "global" else np.concatenate([[1.0], loading])
        rho = attenuated_rho(contract, recovery)
        return float((-0.5 * math.log1p(-rho)) / float(contract["I_infinity"]))


def required_u(
    evaluator: ContinuousRIEvaluator,
    mode: str,
    s: float,
    tau: float,
) -> float:
    lo = evaluator.ri_vector(s, U_MIN)[mode]
    if lo >= tau - 1e-12:
        return U_MIN
    hi = evaluator.ri_vector(s, U_MAX)[mode]
    if hi < tau - 1e-10:
        return math.inf
    return float(
        brentq(
            lambda u: evaluator.ri_vector(s, u)[mode] - tau,
            U_MIN,
            U_MAX,
            xtol=1e-7,
            rtol=1e-11,
            maxiter=100,
        )
    )


def minimum_cost_candidate(
    evaluator: ContinuousRIEvaluator,
    tau_g: float,
    tau_l: float,
) -> tuple[float, float, float] | None:
    targets = {"global": tau_g, **{mode: tau_l for mode in LOCAL_MODES}}
    asymptote = {mode: evaluator.asymptotic_ri(mode, U_MAX) for mode in MODE_FILES}
    if any(targets[mode] > asymptote[mode] + 1e-10 for mode in MODE_FILES):
        return None

    def objective_log(log_s: float) -> float:
        s = float(np.clip(math.exp(log_s), 1.0, S_NUMERICAL_MAX))
        roots = [required_u(evaluator, mode, s, targets[mode]) for mode in MODE_FILES]
        if not np.isfinite(roots).all():
            return 1e30
        return s * max(roots)

    scan_s = np.unique(np.rint(np.geomspace(1, S_NUMERICAL_MAX, 180)).astype(int))
    scan_cost = np.asarray([objective_log(math.log(float(s))) for s in scan_s])
    finite = np.flatnonzero(scan_cost < 1e29)
    if not len(finite):
        return None
    best_index = int(finite[np.argmin(scan_cost[finite])])
    left = max(best_index - 2, 0)
    right = min(best_index + 2, len(scan_s) - 1)
    result = minimize_scalar(
        objective_log,
        bounds=(math.log(float(scan_s[left])), math.log(float(scan_s[right]))),
        method="bounded",
        options={"xatol": 1e-7, "maxiter": 160},
    )
    center = int(round(math.exp(float(result.x))))
    candidate_s = {
        int(scan_s[best_index]),
        *range(max(1, center - 12), min(S_NUMERICAL_MAX, center + 12) + 1),
    }
    candidates = []
    for s in sorted(candidate_s):
        roots = [required_u(evaluator, mode, s, targets[mode]) for mode in MODE_FILES]
        if np.isfinite(roots).all():
            u = max(roots)
            candidates.append((M_TARGET * s * u, float(s), float(u)))
    return min(candidates) if candidates else None


def fixed_budget_candidate(
    evaluator: ContinuousRIEvaluator,
    budget_per_donor: float,
) -> tuple[int, float, dict[str, float]]:
    s_low = max(1, int(math.ceil(budget_per_donor / U_MAX)))
    s_high = max(s_low, int(math.floor(budget_per_donor / U_MIN)))

    def evaluate_s(s_float: float) -> tuple[float, float, dict[str, float]]:
        s = int(np.clip(round(s_float), s_low, s_high))
        u = min(U_MAX, budget_per_donor / s)
        ri = evaluator.ri_vector(s, u)
        return min(ri.values()), u, ri

    scan = np.unique(np.rint(np.geomspace(s_low, s_high, 500)).astype(int))
    values = np.asarray([evaluate_s(int(s))[0] for s in scan])
    order = np.argsort(-values)
    candidates: set[int] = set()
    for index in order[: min(8, len(order))]:
        center = int(scan[index])
        width = max(25, int(math.ceil(center * 0.015)))
        candidates.update(range(max(s_low, center - width), min(s_high, center + width) + 1))
    best = None
    for s in sorted(candidates):
        phi, u, ri = evaluate_s(s)
        key = (phi, -M_TARGET * s * u, s)
        if best is None or key > best[0]:
            best = (key, s, u, ri)
    assert best is not None
    return best[1], best[2], best[3]


def result_fields(s: float, u: float, ri: dict[str, float], target_m: int = M_TARGET) -> dict[str, object]:
    local_values = {mode: ri[mode] for mode in LOCAL_MODES}
    bottleneck = min(ri, key=ri.get)
    return {
        "S_cells_per_donor": int(round(s)),
        "U_UMI_per_cell": float(u),
        "resource_per_donor_UMI": float(s * u),
        "total_resource_UMI": float(target_m * s * u),
        "RI_global": ri["global"],
        "RI_local_T4_naive": ri["local_T4_naive"],
        "RI_local_CytoT_GZMHplus": ri["local_CytoT_GZMHplus"],
        "RI_local_cM": ri["local_cM"],
        "worst_local_RI": min(local_values.values()),
        "balanced_RI": min(ri.values()),
        "bottleneck": DISPLAY[bottleneck],
        "at_U_lower_boundary": abs(u - U_MIN) <= 1e-4,
        "at_U_upper_boundary": abs(u - U_MAX) <= 1e-4,
        "at_numerical_S_cap": int(round(s)) >= S_NUMERICAL_MAX,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--step3-dir", required=True, type=Path)
    parser.add_argument("--step4-dir", required=True, type=Path)
    parser.add_argument("--step5-dir", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable Step 6 output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if (args.step4_dir / "STEP4_STATUS.txt").read_text().strip() != "PASS_Q_DEPTH_MODEL":
        raise RuntimeError("Step 4 is not frozen in PASS state")
    if (args.step5_dir / "STEP5_STATUS.txt").read_text().strip() != "PASS_DISEASE_MI":
        raise RuntimeError("Step 5 is not frozen in PASS state")

    protocol = {
        "version": "SLE_STEP6_DUAL_OPTIMIZATION_V1",
        "fixed_target_donors_M": M_TARGET,
        "cost": "C_M(S,U)=M*S*U; molecular resource proxy, not dollars",
        "trusted_U_domain": [U_MIN, U_MAX],
        "S_domain": "positive integer; 1e6 is a numerical audit cap, not a biological constraint",
        "problem_I": "min M*S*U s.t. RI_G>=tau_G and every RI_L,c>=tau_L",
        "problem_II": "max min{RI_G, RI_L,T4, RI_L,GZMH, RI_L,cM} s.t. M*S*U<=Bmax",
        "tau_G_grid": list(TAU_G_GRID),
        "tau_L_grid": list(TAU_L_GRID),
        "budget_per_donor_million_UMI": list(BUDGET_PER_DONOR_MILLION),
        "local_count_scenario": "donor-aware conservative q10",
        "local_aggregation": "all three Local RI constraints separate; never average",
        "significance_gate_used": False,
        "hidden_validation_expression_opened": False,
        "hidden_biological_endpoints_opened": False,
        "input_checksums": {
            "manifest": sha256(args.manifest),
            "step4_q_parameters": sha256(args.step4_dir / "Q_MODEL_PARAMETERS.csv"),
            "step5_summary": sha256(args.step5_dir / "STEP5_SUMMARY.json"),
        },
    }
    (args.outdir / "STEP6_PROTOCOL_LOCK.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )

    evaluator = ContinuousRIEvaluator(
        args.manifest, args.step3_dir, args.step4_dir, args.step5_dir
    )
    pd.DataFrame(evaluator.support_rows).to_csv(
        args.outdir / "CONTINUOUS_LOCAL_SUPPORT_MODEL.csv", index=False
    )

    ceiling_rows = []
    for mode in MODE_FILES:
        ceiling_rows.append(
            {
                "mode": mode,
                "trusted_U_max": U_MAX,
                "RI_at_S_infinity_Umax": evaluator.asymptotic_ri(mode, U_MAX),
            }
        )
    ceiling_table = pd.DataFrame(ceiling_rows)
    ceiling_table.to_csv(args.outdir / "TRUSTED_REACHABLE_RI_CEILINGS.csv", index=False)

    print("Running Problem I threshold frontier", flush=True)
    minimum_rows = []
    for tau_g in TAU_G_GRID:
        for tau_l in TAU_L_GRID:
            candidate = minimum_cost_candidate(evaluator, tau_g, tau_l)
            row: dict[str, object] = {"tau_G": tau_g, "tau_L": tau_l}
            if candidate is None:
                row.update(
                    {
                        "status": "INFEASIBLE_IN_TRUSTED_DOMAIN",
                        "reason": "one or more thresholds exceed the U<=Umax asymptotic RI ceiling",
                    }
                )
            else:
                _, s, u = candidate
                ri = evaluator.ri_vector(s, u)
                row.update({"status": "FEASIBLE", "reason": ""})
                row.update(result_fields(s, u, ri))
                slacks = {
                    "Global": ri["global"] - tau_g,
                    **{DISPLAY[mode]: ri[mode] - tau_l for mode in LOCAL_MODES},
                }
                row["active_constraint"] = min(slacks, key=slacks.get)
                row["minimum_constraint_slack"] = min(slacks.values())
            minimum_rows.append(row)
            print(f"tau_G={tau_g:.2f}, tau_L={tau_l:.2f}: {row['status']}", flush=True)
    minimum_table = pd.DataFrame(minimum_rows)
    minimum_table.to_csv(args.outdir / "MINIMUM_RESOURCE_THRESHOLD_FRONTIER.csv", index=False)

    print("Running Problem II fixed-budget frontier", flush=True)
    budget_rows = []
    for budget_million in BUDGET_PER_DONOR_MILLION:
        per_donor = budget_million * 1e6
        s, u, ri = fixed_budget_candidate(evaluator, per_donor)
        row = {
            "budget_per_donor_million_UMI": budget_million,
            "total_budget_million_UMI": M_TARGET * budget_million,
            "status": "FEASIBLE",
        }
        row.update(result_fields(s, u, ri))
        row["budget_utilization"] = row["total_resource_UMI"] / (M_TARGET * per_donor)
        budget_rows.append(row)
        print(f"budget={budget_million:.2f}M/donor: S={s}, U={u:.2f}", flush=True)
    budget_table = pd.DataFrame(budget_rows)
    budget_table.to_csv(args.outdir / "FIXED_BUDGET_BALANCED_FRONTIER.csv", index=False)

    # A compact monotonicity checkpoint table, independent of the optimizer.
    checkpoint_rows = []
    for s in (50, 100, 250, 500, 1000, 2500, 5000, 10000, 50000):
        for u in (U_MIN, 500.0, 1000.0, 1500.0, 2000.0, U_MAX):
            ri = evaluator.ri_vector(s, u)
            checkpoint_rows.append({"S": s, "U": u, **{f"RI_{m}": v for m, v in ri.items()}})
    checkpoints = pd.DataFrame(checkpoint_rows)
    checkpoints.to_csv(args.outdir / "RI_MONOTONICITY_CHECKPOINTS.csv", index=False)

    # Fail-closed internal checks.
    feasible = minimum_table.loc[minimum_table["status"] == "FEASIBLE"].copy()
    constraints_ok = bool(
        (feasible["RI_global"] + 2e-7 >= feasible["tau_G"]).all()
        and (feasible["RI_local_T4_naive"] + 2e-7 >= feasible["tau_L"]).all()
        and (feasible["RI_local_CytoT_GZMHplus"] + 2e-7 >= feasible["tau_L"]).all()
        and (feasible["RI_local_cM"] + 2e-7 >= feasible["tau_L"]).all()
    )
    monotone = True
    for column in [x for x in checkpoints.columns if x.startswith("RI_")]:
        pivot = checkpoints.pivot(index="S", columns="U", values=column).sort_index().sort_index(axis=1)
        monotone &= bool((np.diff(pivot.to_numpy(), axis=0) >= -2e-7).all())
        monotone &= bool((np.diff(pivot.to_numpy(), axis=1) >= -2e-7).all())
    budget_monotone = bool(np.all(np.diff(budget_table["balanced_RI"]) >= -2e-7))
    no_s_cap = bool(
        not feasible.get("at_numerical_S_cap", pd.Series(dtype=bool)).fillna(False).any()
        and not budget_table["at_numerical_S_cap"].any()
    )
    checks = {
        "fixed_target_donors_M": M_TARGET,
        "minimum_problem_feasible_rows": int(len(feasible)),
        "minimum_problem_infeasible_rows": int(len(minimum_table) - len(feasible)),
        "all_feasible_threshold_constraints_met": constraints_ok,
        "all_three_local_constraints_separate": True,
        "local_MI_averaged": False,
        "RI_checkpoint_monotone": monotone,
        "fixed_budget_balanced_RI_monotone": budget_monotone,
        "no_reported_solution_at_numerical_S_cap": no_s_cap,
        "hidden_validation_expression_rows_read": 0,
        "significance_gate_used": False,
        "hidden_biological_endpoints_opened": False,
    }
    status = "PASS_DUAL_OPTIMIZATION" if all(
        [constraints_ok, monotone, budget_monotone, no_s_cap, len(feasible) > 0]
    ) else "HOLD_DUAL_OPTIMIZATION"

    illustrative = minimum_table.loc[
        (minimum_table["tau_G"] == 0.75) & (minimum_table["tau_L"] == 0.60)
    ].iloc[0].to_dict()
    summary = {
        "status": status,
        "fixed_target_donors_M": M_TARGET,
        "trusted_U_domain": [U_MIN, U_MAX],
        "problem_I_illustrative_tau_075_060": illustrative,
        "trusted_reachable_RI_ceilings": ceiling_table.to_dict(orient="records"),
        "checks": checks,
    }
    (args.outdir / "STEP6_SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=lambda x: None if pd.isna(x) else x) + "\n"
    )
    (args.outdir / "STEP6_STATUS.txt").write_text(status + "\n")
    (args.outdir / "ACCESS_AUDIT.txt").write_text(
        "h5ad_opened=FALSE\n"
        "pilot_expression_rows_read=0\n"
        "validation_expression_rows_read=0\n"
        "validation_metadata_donors_read=178\n"
        "local_MI_averaged=FALSE\n"
        "significance_gate_used=FALSE\n"
        "hidden_biological_endpoints_opened=FALSE\n"
    )

    if illustrative["status"] == "FEASIBLE":
        design_line = (
            f"Illustrative tau_G=0.75, tau_L=0.60: S={int(illustrative['S_cells_per_donor'])}, "
            f"U={illustrative['U_UMI_per_cell']:.2f}, "
            f"{illustrative['resource_per_donor_UMI']/1e6:.3f} M UMI/donor."
        )
    else:
        design_line = "Illustrative tau_G=0.75, tau_L=0.60 was infeasible."
    report = [
        "# SLE disease application: Step 6 dual optimization",
        "",
        f"**Decision: {status}**",
        "",
        "No H5AD or hidden validation expression was opened. M=178 target donors was fixed before optimization.",
        "",
        "## Problem I: minimum molecular resource",
        "",
        "Minimize M S U subject to Global RI >= tau_G and each of the three Local RI values >= tau_L. Local RI was never averaged.",
        "",
        design_line,
        "The complete threshold frontier, including infeasible high thresholds, is in MINIMUM_RESOURCE_THRESHOLD_FRONTIER.csv.",
        "",
        "## Problem II: maximum balanced information at fixed molecular resource",
        "",
        "For each frozen budget, maximize the minimum of Global, naive-CD4, GZMH+-CD8 and classical-monocyte RI. The complete frontier is in FIXED_BUDGET_BALANCED_FRONTIER.csv.",
        "",
        f"The trusted numerical depth range is {U_MIN:.0f}--{U_MAX:.1f} achieved UMI/cell. A result at U_max is labeled boundary-limited, not proof that deeper sequencing is useless.",
        "",
        "No significance constraint or hidden biological conclusion was used in optimization.",
    ]
    (args.outdir / "STEP6_REPORT.md").write_text("\n".join(report) + "\n")

    files = sorted(
        path for path in args.outdir.iterdir()
        if path.is_file() and path.name != "CHECKSUMS.sha256"
    )
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")
    print(status, flush=True)


if __name__ == "__main__":
    main()
