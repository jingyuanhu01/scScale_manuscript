"""Assemble the Figure 5 snapshot from the original server. Never runs analysis."""
import argparse
import ast
import csv
import hashlib
import re
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original_root", type=Path)
    args = parser.parse_args()
    root = args.original_root.resolve()
    package = Path(__file__).resolve().parent
    files = []
    modules = root / "scinfodesign/scripts"
    outputs = root / "scinfodesign/outputs"

    def stage(number):
        (path,) = outputs.glob(f"{number}_*")
        return path

    def copy(source, relative=None, columns=None):
        target = package / (relative or source.relative_to(root))
        target.parent.mkdir(parents=True, exist_ok=True)
        if columns:
            with source.open(newline="") as src, target.open("w", newline="") as dst:
                writer = csv.DictWriter(dst, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(csv.DictReader(src))
        else:
            shutil.copyfile(source, target)
        files.append((str(source), sha(source), str(target.relative_to(package)),
                      sha(target), "column projection" if columns else "byte copy"))

    final = stage(328)
    analysis = stage(313)
    cost = stage(307)
    snapshots = {
        path.name: path
        for directory in (cost / "source_snapshot", analysis / "source_snapshot")
        for path in directory.glob("*.py")
        if not path.name.startswith("test_")
    }
    for number, name in [
        (307, "plot_sle_monetary_final.py"),
        (314, "finalize_sle_twenty_repeats_usd.py"),
        (320, "reflow_sle_d_whitespace_to_g.py"),
        (328, "reflow_sle_for_single_page.py"),
    ]:
        path = stage(number) / name
        if path.exists():
            snapshots[name] = path
    for name in ["simplify_sle_panel_c.py", "label_sle_panel_c_cost_contours.py",
                 "direct_label_sle_panel_c.py", "split_sle_abundance_errors.py",
                 "focus_sle_panel_d_rna.py", "convert_sle_reference_costs_usd.py"]:
        snapshots[name] = stage(320) / name

    names = set("""
        reflow_sle_for_single_page update_sle_information_retention_label
        finalize_sle_twenty_repeats_usd simplify_sle_panel_c
        label_sle_panel_c_cost_contours direct_label_sle_panel_c
        split_sle_abundance_errors parallel_sle_twenty_bootstraps
        run_sle_monetary_de summarize_sle_monetary_results
        run_sle_step1_metadata_audit run_sle_step2_freeze_pilot
        run_sle_step3_freeze_rmt_reference run_sle_step3b_target_annotation_repair
        run_sle_step3c_celltypist_style_annotation run_sle_step3d_nested_annotation_calibration
        run_sle_retrospective_pipeline
    """.split())
    done = set()
    while names:
        name = min(names)
        names.remove(name)
        candidate = f"{name}.py"
        source = snapshots.get(candidate, modules / candidate)
        copy(source, f"scinfodesign/scripts/{candidate}")
        done.add(name)
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports = [node.module]
            else:
                continue
            names.update(item for item in imports if item not in done
                         and (modules / f"{item}.py").is_file())
        names.update(item for item in re.findall(r"\b([\w]+)\.py\b", source.read_text())
                     if item not in done and item.startswith(("sle_", "run_sle_"))
                     and (modules / f"{item}.py").is_file())

    for path in (analysis / "source_snapshot").glob("*"):
        copy(path)
    for path in (stage(314) / "source_snapshot").glob("*"):
        if path.is_file():
            copy(path)
    copy(analysis / "source_snapshot/fit_sle_edger_retention.R",
         "scinfodesign/scripts/fit_sle_edger_retention.R")
    copy(root / "PA.png")
    copy(final / "pptx/Figure_5_SLE_USD_20repeats_editable_panels.pptx")
    copy(stage(301) / "SLE_B_surfaces.svg", "scinfodesign/outputs/301_sle_information_retention_label/SLE_B_surfaces.svg")
    for path in sorted((final / "figures").iterdir()):
        if path.name.startswith(("Panel_", "PANEL_C_", "PANEL_G_", "P_VALUES_", "CLINICAL_ESTIMATES")) and path.suffix in {".pdf", ".svg", ".csv"}:
            copy(path)
        elif path.name in {"F5_SLE_updated.pdf", "Figure_5_SLE_USD_20repeats.tex", "COMPOSITION_AUDIT.json"}:
            copy(path)
    for name in """
        LAYOUT_DATA_AUDIT.json Figure_5_one_page_block.tex COST_MODEL_LOCK_USD.json
        CURRENCY_CONVERSION.json DISPLAY_METRIC_PLAN.json MAIN_DESIGN_RESULTS_TWENTY_REPEATS.csv
        TABLE_S4_PILOT_SELECTED_FULL.csv PANEL_D_MAIN_MEAN_SD.csv PANEL_D_MAIN_PER_REPEAT.csv
        ALL_DE_METRICS.csv ALL_CLINICAL_EFFECTS_AND_ERRORS.csv ALL_INFORMATION_AND_AUC_METRICS.csv
        MAIN_FEASIBLE_COST_FRONTIER.csv THRESHOLD_GRID_RESULTS_THREE_REPEATS.csv THRESHOLD_DESIGNS.csv
    """.split():
        copy(final / name)
    for name in ["PANEL_D_MAIN_MEAN_SD.csv", "PANEL_D_MAIN_PER_REPEAT.csv"]:
        copy(stage(319) / name)
    for name in """
        PROTOCOL_LOCK.json COST_MODEL_LOCK.json MONETARY_OPTIMUM.json THRESHOLD_DESIGNS.csv
        OPTIMALITY_CERTIFICATES.csv REPRICED_INTEGER_CANDIDATES.csv.gz
        de/DISPLAY_ROWS_LOCK.csv de/FULL_DISCOVERIES_LOCK.csv
        de/REFERENCE_AND_DISPLAY_LOCK.json de/FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv
        figures/PANEL_F_DISPLAY_SOURCE.csv figure_evaluation/BIOLOGICAL_SENTINEL_EFFECTS.csv
        figure_evaluation/DISPLAY_ID_MAP.json
    """.split():
        copy(cost / name)
    clinical = cost / "figure_evaluation/DONOR_BIOLOGY_SUMMARIES.csv"
    copy(clinical, columns=[
        "dataset_id", "disease", "ancestry", "fraction_T4_naive", "fraction_CytoT_GZMHplus",
        "fraction_cM", "module_Up_Pan", "module_Up_Monocyte",
    ])
    # Reuse the same frozen input files and keep the published display-source check.
    for name in ["PANEL_C_FROZEN_INFORMATION_BOUNDARIES.csv",
                 "PANEL_C_DISPLAY_COST_CONTOURS_USD.csv", "PANEL_C_SELECTED_POINT.csv",
                 "PANEL_G_DISPLAY_SOURCE.csv"]:
        copy(stage(320) / "figures" / name)
    for name in ["TWENTY_REPEAT_EXTENSION_LOCK.json", "PROTOCOL_LOCK.json",
                 "CHECKPOINT_PREFIX_REUSE_AUDIT.json", "PIPELINE_COMPLETE.json", "DE_SUMMARY_AUDIT.json"]:
        copy(analysis / name)
    copy(stage(306) / "FROZEN_INFORMATION_MODEL_AUDIT.json")
    copy(analysis / "parallel_bootstraps/EXECUTION_ONLY_AMENDMENT.json")
    copy(stage(138) / "STEP2_SPLIT_SUMMARY.json")
    copy(stage(326) / "SLE_Methods_concise.tex")
    copy(stage(314) / "provenance/ECB_USD_per_EUR_annual_average_2021.csv")
    for name in ("SESSION_INFO.txt", "PACKAGE_MANIFEST.csv"):
        copy(analysis / "de/environment" / name)
    # Lightweight model inputs. Original lock digests remain usable.
    upstream = stage(185)
    for name in """
        step3_reference/STEP3_SUMMARY.json step4_depth_law/Q_MODEL_PARAMETERS.csv
        step5_disease_mi/STEP5_SUMMARY.json planning/CONTINUOUS_LOCAL_SUPPORT_MODEL.csv
        planning/READS_AWARE_OPTIMUM.json step5_disease_mi/PILOT_DONOR_CELL_SUPPORT.csv
    """.split():
        copy(upstream / name)
    for pattern in ("step3_reference/FROZEN_*_RMT_BASIS.npz",
                    "step5_disease_mi/DISEASE_MI_CONTRACT_*.npz"):
        for path in sorted(upstream.glob(pattern)):
            copy(path)
    bridge = root / "case2_sle_case_level_20260909T151030Z"
    copy(bridge / "case_level/partial_pooling_michaelis_menten_summary.json")
    for path in (bridge / "code").glob("*.py"):
        copy(path)
    with (package / "SOURCE_MANIFEST.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["original_path", "original_sha256", "package_path", "package_sha256", "operation"])
        writer.writerows(sorted(files, key=lambda row: row[2]))


if __name__ == "__main__":
    main()
