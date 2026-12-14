#!/usr/bin/env python3
"""One cost, one threshold pair, all 256 eligible donors; no outcome retuning."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from run_sle_reads_aware_planning import (
    DEFAULT_BRIDGE, TAU_G, TAU_L, optimize_reads, requirement_at_s, umi_to_reads, sha256)
from run_sle_step6_dual_optimization import (
    ContinuousRIEvaluator, MODE_FILES, LOCAL_MODES, U_MIN, U_MAX, result_fields, DISPLAY)
from run_sle_step5_disease_mi import S_SURFACE, U_SURFACE


def main():
    p = argparse.ArgumentParser()
    for name in ("manifest", "step3-dir", "step4-dir", "step5-dir", "outdir"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--bridge-summary", type=Path, default=DEFAULT_BRIDGE)
    args = p.parse_args()
    if args.outdir.exists() and any(args.outdir.iterdir()):
        raise RuntimeError("use a new output directory")
    args.outdir.mkdir(parents=True, exist_ok=True)
    if (args.step5_dir/"STEP5_STATUS.txt").read_text().strip() != "PASS_DISEASE_MI":
        raise RuntimeError("corrected pilot disease model has not passed")
    summary = json.loads((args.step5_dir/"STEP5_SUMMARY.json").read_text())
    if summary.get("target_scope") != "all_eligible":
        raise RuntimeError("Step 5 must use the same 256-donor target")
    bridge = json.loads(args.bridge_summary.read_text())
    uinf, k = float(bridge["u_infinity"]["case_estimate"]), float(bridge["k_half_reads_per_cell"]["case_estimate"])
    if bridge.get("n_libraries") != 8 or not (uinf > U_MAX and k > 0):
        raise RuntimeError("invalid calibrated reads-to-UMI bridge")
    evaluator = ContinuousRIEvaluator(args.manifest, args.step3_dir, args.step4_dir, args.step5_dir, "all_eligible")
    evaluator.target.to_csv(args.outdir/"TARGET_DONORS.csv", index=False)
    pd.DataFrame(evaluator.support_rows).to_csv(args.outdir/"CONTINUOUS_LOCAL_SUPPORT_MODEL.csv", index=False)
    selected, coarse = optimize_reads(evaluator, uinf, k)
    coarse.to_csv(args.outdir/"COARSE_OPTIMIZATION_SCAN.csv", index=False)
    targets = {"global": TAU_G, **{m: TAU_L for m in LOCAL_MODES}}
    lower_u = max(U_MIN if evaluator.asymptotic_ri(m, U_MIN) >= t else
                  brentq(lambda u: evaluator.asymptotic_ri(m, u)-t, U_MIN, U_MAX)
                  for m, t in targets.items())
    lower_r = float(umi_to_reads(lower_u, uinf, k))
    upper_s = math.ceil(selected["raw_read_pairs_per_donor"]/lower_r)
    rows = []
    best = (float(selected["raw_read_pairs_per_donor"]), int(selected["S_cells_per_donor"]),
            float(selected["U_UMI_per_cell"]))
    for s in range(1, upper_s+1):
        u, active, _ = requirement_at_s(evaluator, s, targets)
        if np.isfinite(u):
            r = float(umi_to_reads(u, uinf, k)); cost = s*r
            rows.append({"S": s, "U": u, "R": r, "read_pairs_per_donor": cost})
            best = min(best, (cost, s, u))
        if s%500 == 0:
            print(f"integer optimum audit: {s}/{upper_s}", flush=True)
    cost, s, u = best
    r = float(umi_to_reads(u, uinf, k))
    selected = result_fields(s, u, evaluator.ri_vector(s, u), evaluator.target_m)
    _, active, roots = requirement_at_s(evaluator, s, targets)
    selected.update({"R_raw_GEX_read_pairs_per_cell": r, "raw_read_pairs_per_donor": cost,
        "total_raw_GEX_read_pairs": evaluator.target_m*cost, "target_donors_M": evaluator.target_m,
        "active_constraint": DISPLAY[active], "required_U_by_constraint": roots,
        "tau_G": TAU_G, "tau_L_each_local": TAU_L})
    pd.DataFrame(rows).to_csv(args.outdir/"INTEGER_OPTIMUM_AUDIT.csv", index=False)
    surface = [{"mode": m, "S": int(s0), "U": float(u0),
                "count_scenario": "deterministic" if m == "global" else "conservative_q10",
                "RI_disease": evaluator.ri(m, float(s0), float(u0))}
               for m in MODE_FILES for s0 in S_SURFACE for u0 in U_SURFACE]
    pd.DataFrame(surface).to_csv(args.outdir/"DISEASE_GLOBAL_LOCAL_RI_SURFACES.csv", index=False)
    result = {"status": "PASS_RETROSPECTIVE_256_OPTIMIZATION", "selected_design": selected,
        "target_scope": "all_eligible", "classification": "retrospective within-study design",
        "objective": "minimize M*S*R; raw GEX read pairs; pilot expenditure not added",
        "integer_search_upper_bound": upper_s, "central_bridge": {"u_infinity": uinf, "k_half_reads_per_cell": k},
        "input_checksums": {"manifest": sha256(args.manifest),
            "step3_summary": sha256(args.step3_dir/"STEP3_SUMMARY.json"),
            "step4_parameters": sha256(args.step4_dir/"Q_MODEL_PARAMETERS.csv"),
            "step5_summary": sha256(args.step5_dir/"STEP5_SUMMARY.json"), "bridge": sha256(args.bridge_summary)}}
    (args.outdir/"READS_AWARE_OPTIMUM.json").write_text(json.dumps(result, indent=2)+"\n")
    (args.outdir/"STATUS.txt").write_text(result["status"]+"\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
