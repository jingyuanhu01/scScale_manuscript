#!/usr/bin/env python3
"""06: Validate the completed representation-information scaling pipeline."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pipeline_config import (
    N_CELLS,
    N_HVG,
    N_UMI_LEVELS,
    N_UMI_REPLICATES,
    U_MIN,
    result_dir,
)


OUTPUT = result_dir("06_validation")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    views = result_dir("01_log_umi_views")
    scaling = result_dir("05_representation_information_scaling")
    manifest = pd.read_csv(views / "01_view_manifest.csv")
    expected_views = (N_UMI_LEVELS - 1) * N_UMI_REPLICATES + 1
    checks: list[dict[str, object]] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"{name}: {detail}")

    check("view count", len(manifest) == expected_views, f"observed={len(manifest)} expected={expected_views}")
    check("one UMI anchor", manifest["is_reference"].sum() == 1, str(manifest["is_reference"].value_counts().to_dict()))
    check("minimum target U", np.isclose(manifest["target_U"].min(), U_MIN), str(manifest["target_U"].min()))
    check("maximum sampling rate", np.isclose(manifest["sampling_rate"].max(), 1), str(manifest["sampling_rate"].max()))
    unique_depths = manifest.drop_duplicates("depth_index").sort_values("depth_index")
    log_steps = np.diff(np.log(unique_depths["target_U"].to_numpy()))
    check("log-spaced target U", np.allclose(log_steps, log_steps[0], rtol=1e-8, atol=1e-10), f"range={log_steps.min()}..{log_steps.max()}")
    expected_rates = unique_depths["target_U"] / unique_depths["target_U"].max()
    check("rates derived from target U", np.allclose(unique_depths["sampling_rate"], expected_rates), "sampling_rate == target_U/U_max")
    check("positive realized depths", bool((manifest["U"] > 0).all()), f"min={manifest['U'].min()}")

    clustering_config = json.loads(
        (result_dir("02_clustering_representations") / "02_manifest.json").read_text()
    )
    task_dimensions = {
        "clustering": int(clustering_config["effective_rank"]),
        "pseudotime": 5,
        "network": 8,
    }
    all_points = pd.read_csv(scaling / "05_all_representation_mi_points.csv")
    all_curves = pd.read_csv(scaling / "05_all_representation_curves.csv")
    parameters = pd.read_csv(scaling / "05_all_fit_parameters.csv")
    optimizer_warnings: list[dict[str, object]] = []
    for task, dimension in task_dimensions.items():
        points = all_points.loc[all_points["task"] == task].copy()
        curve = all_curves.loc[all_curves["task"] == task].sort_values("U")
        task_parameters = parameters.loc[parameters["task"] == task]
        check(f"{task} point count", len(points) == expected_views, f"observed={len(points)}")
        check(f"{task} depth count", points["depth_index"].nunique() == N_UMI_LEVELS, f"observed={points['depth_index'].nunique()}")
        check(f"{task} dimension", bool((points["d"] == dimension).all()), str(points["d"].unique()))
        check(f"{task} finite nonnegative MI", bool(np.isfinite(points["I_empirical"]).all() and (points["I_empirical"] >= 0).all()), f"range={points['I_empirical'].min()}..{points['I_empirical'].max()}")
        differences = np.diff(curve["I_fitted"].to_numpy())
        check(f"{task} monotone fitted curve", bool((differences >= -1e-9).all()), f"min delta={differences.min()}")
        check(
            f"{task} finite fit parameters",
            bool(np.isfinite(task_parameters["estimate"]).all()),
            f"range={task_parameters['estimate'].min()}..{task_parameters['estimate'].max()}",
        )
        convergence_codes = sorted(task_parameters["convergence"].unique().tolist())
        check(
            f"{task} optimizer returned a finite terminal status",
            set(convergence_codes).issubset({0, 10}),
            f"codes={convergence_codes}; 10 denotes a degenerate Nelder-Mead simplex",
        )
        if convergence_codes != [0]:
            optimizer_warnings.append({
                "task": task,
                "warning": "Nelder-Mead ended with a degenerate simplex after producing a finite monotone fit",
                "convergence_codes": convergence_codes,
            })

    pd.DataFrame(checks).to_csv(OUTPUT / "06_validation_checks.csv", index=False)
    summary = {
        "status": "validated",
        "checks_passed": len(checks),
        "views": expected_views,
        "depths": N_UMI_LEVELS,
        "U_min": U_MIN,
        "input_cells": N_CELLS,
        "input_hvgs": N_HVG,
        "tasks": list(task_dimensions),
        "optimizer_warnings": optimizer_warnings,
    }
    (OUTPUT / "06_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
