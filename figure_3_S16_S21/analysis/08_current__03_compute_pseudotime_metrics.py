#!/usr/bin/env python3
"""03: Compare every independently inferred DPT ordering with molecular reference."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from pipeline_config import REPRESENTATION_RESULTS, result_dir


OUTPUT = result_dir("03_pseudotime_metrics")
VALUES = REPRESENTATION_RESULTS / "03_pseudotime_representations/03_pseudotime_values.csv.gz"
VIEW_MANIFEST = REPRESENTATION_RESULTS / "01_log_umi_views/01_view_manifest.csv"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(VIEW_MANIFEST)
    values = pd.read_csv(VALUES, dtype={"cell_id": str})
    reference = values.loc[values["view_id"] == "molecular_reference", ["cell_id", "pseudotime"]]
    reference = reference.rename(columns={"pseudotime": "reference_pseudotime"})
    reference_sd = float(reference["reference_pseudotime"].std(ddof=1))
    rows = []
    for _, view in manifest.iterrows():
        view_id = str(view["view_id"])
        query = values.loc[values["view_id"] == view_id, ["cell_id", "pseudotime"]]
        aligned = reference.merge(query, on="cell_id", validate="one_to_one")
        x = aligned["reference_pseudotime"].to_numpy()
        y = aligned["pseudotime"].to_numpy()
        tau = float(kendalltau(x, y, variant="b").statistic)
        rmse = float(np.sqrt(np.mean((x - y) ** 2)))
        rows.append({
            **view.to_dict(),
            "pseudotime_spearman": float(spearmanr(x, y).statistic),
            "pseudotime_concordance_index": (tau + 1.0) / 2.0,
            "pseudotime_normalized_rmse": rmse / reference_sd,
            "pseudotime_rmse": rmse,
        })
        print(f"03 {view_id}: rho={rows[-1]['pseudotime_spearman']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "03_pseudotime_metrics.csv", index=False)
    (OUTPUT / "03_manifest.json").write_text(json.dumps({
        "reference": "independently inferred molecular-reference DPT",
        "metrics": {
            "pseudotime_spearman": "cell-level rank correlation",
            "pseudotime_concordance_index": "(Kendall tau-b + 1) / 2",
            "pseudotime_normalized_rmse": "RMSE divided by molecular-reference pseudotime SD; lower is better",
        },
    }, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
