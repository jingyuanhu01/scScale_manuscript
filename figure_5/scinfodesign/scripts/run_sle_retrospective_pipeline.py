#!/usr/bin/env python3
"""Resume the approved SLE rebuild; stop rather than relax any scientific gate."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild-dir", type=Path, required=True)
    args = p.parse_args()
    base = args.rebuild_dir.resolve()
    h5ad = ROOT/"scinfodesign/data/sle_science2022/sle_science2022_cellxgene.h5ad"
    manifest = ROOT/"scinfodesign/outputs/138_sle_step2_frozen_split/FROZEN_DONOR_ROLE_MANIFEST.csv"
    endpoints = ROOT/"scinfodesign/outputs/147_sle_step8_frozen_validation_protocol"
    if not (endpoints/"STEP8_PROTOCOL_LOCK.json").exists():
        matches = list((ROOT/"scinfodesign/outputs").glob("147*/STEP8_PROTOCOL_LOCK.json"))
        if len(matches) != 1:
            raise RuntimeError("cannot uniquely resolve the frozen endpoint protocol")
        endpoints = matches[0].parent
    hgnc = base/"hgnc_complete_set_20260919.tsv"
    if not hgnc.exists():
        raise RuntimeError("the frozen official HGNC reference must be present")
    scripts = ROOT/"scinfodesign/scripts"
    shared = ["--h5ad", str(h5ad), "--manifest", str(manifest)]
    refs = ["--step3-dir", str(base/"step3_reference"), "--step4-dir", str(base/"step4_depth_law")]
    model = refs+["--step5-dir", str(base/"step5_disease_mi")]
    stages = [
        ("reference", base/"step3_reference/STEP3_STATUS.txt", "PASS_RMT_REFERENCE",
         "run_sle_step3_freeze_rmt_reference.py", shared+["--reference-only", "--outdir", str(base/"step3_reference")]),
        ("depth", base/"step4_depth_law/STEP4_STATUS.txt", "PASS_Q_DEPTH_MODEL",
         "run_sle_step4_q_depth_law.py", shared+refs[:2]+["--outdir", str(base/"step4_depth_law")]),
        ("nested_references", base/"nested_pilot_references/STATUS.txt", "PASS_NESTED_PILOT_REPRESENTATIONS",
         "build_sle_pilot_crossfit_cache.py", shared+["--outdir", str(base/"nested_pilot_references")]),
        ("disease", base/"step5_disease_mi/STEP5_STATUS.txt", "PASS_DISEASE_MI",
         "run_sle_step5_disease_mi.py", shared+refs+["--crossfit-cache-dir", str(base/"nested_pilot_references"),
             "--target-scope", "all_eligible", "--outdir", str(base/"step5_disease_mi")]),
        ("planning", base/"planning/STATUS.txt", "PASS_RETROSPECTIVE_256_OPTIMIZATION",
         "run_sle_retrospective_optimization.py", ["--manifest", str(manifest)]+model+["--outdir", str(base/"planning")]),
        ("evaluation", base/"evaluation/STEP9_STATUS.txt", "RETROSPECTIVE_256_EVALUATION_COMPLETE",
         "run_sle_retrospective_evaluation.py", shared+model+["--step8-dir", str(endpoints),
             "--design-json", str(base/"planning/READS_AWARE_OPTIMUM.json"),
             "--hgnc-table", str(hgnc), "--outdir", str(base/"evaluation")]),
        ("biology_bootstrap", base/"evaluation/BIOLOGICAL_PRESERVATION_WITH_BOOTSTRAP.csv", None,
         "run_sle_new_design_posthoc_biology_bootstrap.py", ["--outdir", str(base/"evaluation")]),
        ("figure", base/"figure/Figure_SLE_minimum_budget_case_main.pdf", None,
         "make_sle_retrospective_figure.py", ["--rebuild-dir", str(base)]),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4", MPLBACKEND="Agg")
    for name, status_path, expected, script, arguments in stages:
        if status_path.exists():
            if expected is not None and status_path.read_text().strip() != expected:
                raise RuntimeError(f"{name}: scientific gate did not pass; no automatic retuning")
            print(f"skip completed stage: {name}", flush=True)
            continue
        print(f"start stage: {name}", flush=True)
        with (base/f"RUN_{name}.log").open("a") as logfile:
            process = subprocess.Popen([sys.executable, str(scripts/script), *arguments], cwd=ROOT,
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                print(line, end="", flush=True); logfile.write(line); logfile.flush()
            if process.wait() != 0:
                raise RuntimeError(f"{name}: execution failed; see RUN_{name}.log")
        if not status_path.exists() or (expected is not None and status_path.read_text().strip() != expected):
            raise RuntimeError(f"{name}: did not meet unchanged gate; downstream stages not run")
    print("RETROSPECTIVE_PIPELINE_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
