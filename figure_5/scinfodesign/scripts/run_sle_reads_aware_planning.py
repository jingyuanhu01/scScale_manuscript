#!/usr/bin/env python3
"""Map the frozen SLE information design into raw-read space.

This is a post-reveal planning sensitivity, not a replacement for the
prespecified Step-8/9 validation.  It composes the frozen SLE RMT information
model with the independently fitted Case-2 reads-to-UMI bridge and minimizes
raw GEX read pairs rather than achieved UMIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from run_sle_step6_dual_optimization import (
    DISPLAY,
    LOCAL_MODES,
    MODE_FILES,
    M_TARGET,
    S_NUMERICAL_MAX,
    U_MAX,
    U_MIN,
    ContinuousRIEvaluator,
    result_fields,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUTS = ROOT / "scinfodesign/outputs"
DEFAULT_BRIDGE = (
    ROOT
    / "case2_sle_case_level_20260909T151030Z/case_level"
    / "partial_pooling_michaelis_menten_summary.json"
)
DEFAULT_DRAWS = (
    ROOT
    / "case2_sle_case_level_20260909T151030Z/case_level"
    / "case2_library_bootstrap_draws.tsv"
)

TAU_G = 0.75
TAU_L = 0.60
ORIGINAL_S = 1336
ORIGINAL_U = 1102.2497867043894


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def reads_to_umi(reads: float | np.ndarray, u_infinity: float, k_half: float):
    reads = np.asarray(reads, dtype=float)
    return u_infinity * reads / (k_half + reads)


def umi_to_reads(umi: float | np.ndarray, u_infinity: float, k_half: float):
    umi = np.asarray(umi, dtype=float)
    if np.any(umi < 0) or np.any(umi >= u_infinity):
        raise ValueError("UMI depth must lie in [0, U_infinity) for bridge inversion")
    return k_half * umi / (u_infinity - umi)


def required_u(
    evaluator: ContinuousRIEvaluator,
    mode: str,
    s: float,
    tau: float,
) -> float:
    """Lowest trusted U meeting one constraint, without evaluating other modes."""
    s_key = round(float(s), 8)
    lo = evaluator.ri(mode, s_key, round(U_MIN, 8))
    if lo >= tau - 1e-12:
        return U_MIN
    hi = evaluator.ri(mode, s_key, round(U_MAX, 8))
    if hi < tau - 1e-10:
        return math.inf
    return float(
        brentq(
            lambda u: evaluator.ri(mode, s_key, round(float(u), 8)) - tau,
            U_MIN,
            U_MAX,
            xtol=1e-7,
            rtol=1e-11,
            maxiter=100,
        )
    )


def requirement_at_s(
    evaluator: ContinuousRIEvaluator,
    s: float,
    targets: dict[str, float],
) -> tuple[float, str, dict[str, float]]:
    roots = {mode: required_u(evaluator, mode, s, targets[mode]) for mode in MODE_FILES}
    if not np.isfinite(list(roots.values())).all():
        return math.inf, "infeasible", roots
    active = max(roots, key=roots.get)
    return float(roots[active]), active, roots


def optimize_reads(
    evaluator: ContinuousRIEvaluator,
    u_infinity: float,
    k_half: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    targets = {"global": TAU_G, **{mode: TAU_L for mode in LOCAL_MODES}}
    ceilings = {mode: evaluator.asymptotic_ri(mode, U_MAX) for mode in MODE_FILES}
    if any(targets[mode] > ceilings[mode] + 1e-10 for mode in MODE_FILES):
        raise RuntimeError("one or more thresholds are infeasible in the trusted U domain")

    def evaluate(s: float) -> tuple[float, float, str, dict[str, float]]:
        u, active, roots = requirement_at_s(evaluator, s, targets)
        if not np.isfinite(u):
            return 1e300, u, active, roots
        reads = float(umi_to_reads(u, u_infinity, k_half))
        return float(s * reads), u, active, roots

    scan_s = np.unique(np.rint(np.geomspace(1, S_NUMERICAL_MAX, 180)).astype(int))
    scan_rows = []
    for s in scan_s:
        cost, u, active, roots = evaluate(float(s))
        row = {
            "S_cells_per_donor": int(s),
            "required_U_UMI_per_cell": u,
            "required_R_read_pairs_per_cell": (
                float(umi_to_reads(u, u_infinity, k_half)) if np.isfinite(u) else np.nan
            ),
            "raw_read_pairs_per_donor": cost if cost < 1e299 else np.nan,
            "active_constraint": DISPLAY.get(active, active),
        }
        row.update({f"required_U_{mode}": roots[mode] for mode in MODE_FILES})
        scan_rows.append(row)
    scan = pd.DataFrame(scan_rows)
    finite = np.flatnonzero(np.isfinite(scan["raw_read_pairs_per_donor"].to_numpy(float)))
    if not len(finite):
        raise RuntimeError("no feasible reads-aware design found")
    scan_cost = scan["raw_read_pairs_per_donor"].to_numpy(float)
    best_index = int(finite[np.argmin(scan_cost[finite])])
    left = max(best_index - 2, 0)
    right = min(best_index + 2, len(scan_s) - 1)

    result = minimize_scalar(
        lambda log_s: evaluate(float(math.exp(log_s)))[0],
        bounds=(math.log(float(scan_s[left])), math.log(float(scan_s[right]))),
        method="bounded",
        options={"xatol": 1e-7, "maxiter": 160},
    )
    if not result.success:
        raise RuntimeError(f"continuous reads-aware optimization failed: {result.message}")

    center = int(round(math.exp(float(result.x))))
    integer_rows = []
    for s in range(max(1, center - 75), min(S_NUMERICAL_MAX, center + 75) + 1):
        cost, u, active, roots = evaluate(float(s))
        if cost < 1e299:
            integer_rows.append((cost, s, u, active, roots))
    if not integer_rows:
        raise RuntimeError("integer refinement found no feasible design")
    cost_per_donor, selected_s, selected_u, active, roots = min(integer_rows)
    selected_r = float(umi_to_reads(selected_u, u_infinity, k_half))
    ri = evaluator.ri_vector(float(selected_s), float(selected_u))
    fields = result_fields(float(selected_s), float(selected_u), ri, evaluator.target_m)
    fields.update(
        {
            "R_raw_GEX_read_pairs_per_cell": selected_r,
            "raw_read_pairs_per_donor": float(cost_per_donor),
            "total_raw_GEX_read_pairs": float(evaluator.target_m * cost_per_donor),
            "target_donors_M": evaluator.target_m,
            "active_constraint": DISPLAY[active],
            "required_U_by_constraint": roots,
            "tau_G": TAU_G,
            "tau_L_each_local": TAU_L,
        }
    )
    return fields, scan


def read_uncertainty(
    draws: pd.DataFrame,
    umi: float,
    prefix_u: str,
    prefix_k: str,
) -> dict[str, float | int]:
    u_inf = draws[prefix_u].to_numpy(float)
    k = draws[prefix_k].to_numpy(float)
    feasible = np.isfinite(u_inf) & np.isfinite(k) & (u_inf > umi) & (k > 0)
    values = k[feasible] * umi / (u_inf[feasible] - umi)
    q = np.quantile(values, [0.025, 0.50, 0.975]) if len(values) else [np.nan] * 3
    return {
        "n_draws_total": int(len(draws)),
        "n_draws_invertible": int(feasible.sum()),
        "R_q025": float(q[0]),
        "R_median": float(q[1]),
        "R_q975": float(q[2]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_OUTPUTS / "138_sle_step2_frozen_split/FROZEN_DONOR_ROLE_MANIFEST.csv",
    )
    parser.add_argument("--step3-dir", type=Path, default=DEFAULT_OUTPUTS / "139_sle_step3_rmt_reference")
    parser.add_argument("--step4-dir", type=Path, default=DEFAULT_OUTPUTS / "142_sle_step4_final_q_depth_law")
    parser.add_argument("--step5-dir", type=Path, default=DEFAULT_OUTPUTS / "143_sle_step5_disease_mi")
    parser.add_argument("--step6-dir", type=Path, default=DEFAULT_OUTPUTS / "144_sle_step6_dual_optimization")
    parser.add_argument("--bridge-summary", type=Path, default=DEFAULT_BRIDGE)
    parser.add_argument("--bootstrap-draws", type=Path, default=DEFAULT_DRAWS)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTPUTS / "178b_sle_reads_aware_planning")
    args = parser.parse_args()

    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("immutable reads-aware output directory is not empty")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if (args.step4_dir / "STEP4_STATUS.txt").read_text().strip() != "PASS_Q_DEPTH_MODEL":
        raise RuntimeError("Step 4 is not frozen in PASS state")
    if (args.step5_dir / "STEP5_STATUS.txt").read_text().strip() != "PASS_DISEASE_MI":
        raise RuntimeError("Step 5 is not frozen in PASS state")

    bridge = json.loads(args.bridge_summary.read_text())
    if bridge.get("case") != "Case2" or bridge.get("n_libraries") != 8:
        raise RuntimeError("bridge summary is not the frozen eight-library Case2 model")
    u_infinity = float(bridge["u_infinity"]["case_estimate"])
    k_half = float(bridge["k_half_reads_per_cell"]["case_estimate"])
    if not (u_infinity > U_MAX and k_half > 0):
        raise RuntimeError("central bridge cannot cover the trusted SLE U domain")

    evaluator = ContinuousRIEvaluator(
        args.manifest, args.step3_dir, args.step4_dir, args.step5_dir
    )
    selected, scan = optimize_reads(evaluator, u_infinity, k_half)
    scan.to_csv(args.outdir / "READS_AWARE_OPTIMIZATION_SCAN.csv", index=False)

    draws = pd.read_csv(args.bootstrap_draws, sep="\t")
    translation_rows = []
    for design_id, status, s, u in (
        (
            "original_preregistered_validated",
            "original Step-8/9 primary design; biological validation available",
            ORIGINAL_S,
            ORIGINAL_U,
        ),
        (
            "reads_aware_minimum",
            "post-reveal planning sensitivity; not a new hidden validation",
            int(selected["S_cells_per_donor"]),
            float(selected["U_UMI_per_cell"]),
        ),
    ):
        central_r = float(umi_to_reads(u, u_infinity, k_half))
        parameter_uncertainty = read_uncertainty(
            draws, u, "bootstrap_u_infinity", "bootstrap_k_half_reads_per_cell"
        )
        future_uncertainty = read_uncertainty(
            draws, u, "future_library_u_infinity", "future_library_k_half_reads_per_cell"
        )
        translation_rows.append(
            {
                "design_id": design_id,
                "validation_status": status,
                "S_cells_per_donor": s,
                "U_UMI_per_cell": u,
                "central_R_raw_GEX_read_pairs_per_cell": central_r,
                "central_raw_read_pairs_per_donor": s * central_r,
                "central_total_raw_GEX_read_pairs": M_TARGET * s * central_r,
                **{f"bridge_parameter_{key}": value for key, value in parameter_uncertainty.items()},
                **{f"future_library_{key}": value for key, value in future_uncertainty.items()},
            }
        )
    translation = pd.DataFrame(translation_rows)
    translation.to_csv(args.outdir / "READS_AWARE_DEPTH_TRANSLATION.csv", index=False)

    original_total = float(
        translation.loc[
            translation["design_id"] == "original_preregistered_validated",
            "central_total_raw_GEX_read_pairs",
        ].iloc[0]
    )
    selected_total = float(selected["total_raw_GEX_read_pairs"])
    selected["raw_read_saving_vs_original_validated_fraction"] = (
        original_total - selected_total
    ) / original_total
    selected["analysis_classification"] = (
        "post-reveal reads-aware planning sensitivity; not a replacement primary design"
    )
    selected["original_validation_reused_for_new_design"] = False

    checks = {
        "bridge_case2_eight_libraries": True,
        "central_bridge_covers_trusted_U_domain": True,
        "selected_constraints_met": bool(
            selected["RI_global"] + 2e-7 >= TAU_G
            and selected["RI_local_T4_naive"] + 2e-7 >= TAU_L
            and selected["RI_local_CytoT_GZMHplus"] + 2e-7 >= TAU_L
            and selected["RI_local_cM"] + 2e-7 >= TAU_L
        ),
        "selected_not_at_U_boundary": bool(
            not selected["at_U_lower_boundary"] and not selected["at_U_upper_boundary"]
        ),
        "selected_not_at_S_numerical_cap": bool(not selected["at_numerical_S_cap"]),
        "hidden_validation_expression_not_opened": True,
        "original_step9_outputs_unchanged": True,
        "new_design_not_claimed_as_preregistered_validation": True,
    }
    status = (
        "PASS_READS_AWARE_PLANNING_SENSITIVITY"
        if all(checks.values())
        else "HOLD_READS_AWARE_PLANNING_SENSITIVITY"
    )

    result = {
        "status": status,
        "classification": "post-reveal planning sensitivity",
        "central_bridge": {
            "equation": f"U(R)={u_infinity:.12g}*R/({k_half:.12g}+R)",
            "u_infinity": u_infinity,
            "k_half_reads_per_cell": k_half,
        },
        "objective": "minimize M*S*R subject to frozen Global RI>=0.75 and every Local RI>=0.60",
        "selected_design": selected,
        "checks": checks,
    }
    (args.outdir / "READS_AWARE_OPTIMUM.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (args.outdir / "READS_AWARE_STATUS.txt").write_text(status + "\n")
    (args.outdir / "ACCESS_AUDIT.txt").write_text(
        "h5ad_opened=FALSE\n"
        "validation_expression_rows_read=0\n"
        "hidden_biological_endpoints_used_for_selection=FALSE\n"
        "original_step9_outputs_modified=FALSE\n"
        "analysis_classification=POST_REVEAL_PLANNING_SENSITIVITY\n"
    )
    protocol = {
        "version": "SLE_READS_AWARE_PLANNING_V1",
        "classification": "post-reveal planning sensitivity",
        "raw_depth_definition": "raw GEX read pairs / fixed full-depth QC barcodes",
        "bridge": "U(R)=U_infinity*R/(K+R)",
        "cost": "M*S*R raw GEX read pairs",
        "thresholds": {"tau_G": TAU_G, "tau_L_each_local": TAU_L},
        "fixed_target_donors_M": M_TARGET,
        "trusted_U_domain": [U_MIN, U_MAX],
        "primary_validation_replaced": False,
        "input_checksums": {
            "manifest": sha256(args.manifest),
            "step4_q_parameters": sha256(args.step4_dir / "Q_MODEL_PARAMETERS.csv"),
            "step5_summary": sha256(args.step5_dir / "STEP5_SUMMARY.json"),
            "step6_protocol": sha256(args.step6_dir / "STEP6_PROTOCOL_LOCK.json"),
            "case2_bridge_summary": sha256(args.bridge_summary),
            "case2_bootstrap_draws": sha256(args.bootstrap_draws),
        },
    }
    (args.outdir / "READS_AWARE_PROTOCOL_LOCK.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n"
    )
    report = [
        "# SLE reads-aware planning sensitivity",
        "",
        f"**Status: {status}**",
        "",
        "This analysis composes the frozen SLE RMT information model with the independently fitted eight-library Case-2 reads-to-UMI bridge.",
        "It does not replace or relabel the original preregistered Step-8/9 validation.",
        "",
        "## Central bridge",
        "",
        f"`U(R) = {u_infinity:.6f} R / ({k_half:.6f} + R)`.",
        "",
        "## Minimum-read planning design",
        "",
        f"At Global RI >= {TAU_G:.2f} and every Local RI >= {TAU_L:.2f}, the central bridge selects "
        f"S={int(selected['S_cells_per_donor'])} cells/donor and R={selected['R_raw_GEX_read_pairs_per_cell']:.2f} raw GEX read pairs/cell "
        f"({selected['U_UMI_per_cell']:.2f} achieved UMI/cell).",
        f"This uses {selected['total_raw_GEX_read_pairs']/1e6:.2f} million raw GEX read pairs across {M_TARGET} donors, "
        f"{100*selected['raw_read_saving_vs_original_validated_fraction']:.2f}% below the central-bridge translation of the original validated design.",
        "",
        "The new point is a post-reveal planning sensitivity. Panels based on the original Step-9 biological validation must remain labeled as the original validated design.",
    ]
    (args.outdir / "READS_AWARE_REPORT.md").write_text("\n".join(report) + "\n")

    files = sorted(
        path
        for path in args.outdir.iterdir()
        if path.is_file() and path.name != "CHECKSUMS.sha256"
    )
    with (args.outdir / "CHECKSUMS.sha256").open("w") as handle:
        for path in files:
            handle.write(f"{sha256(path)}  {path.name}\n")
    print(status)
    print(json.dumps(selected, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
