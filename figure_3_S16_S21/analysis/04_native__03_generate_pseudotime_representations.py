#!/usr/bin/env python3
"""03: Generate diffusion-pseudotime spline representations for every view."""

from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd
from patsy import dmatrix
import scanpy as sc

from pipeline_config import (
    METADATA,
    N_NEIGHBORS,
    PSEUDOTIME_RANK,
    PSEUDOTIME_SPLINE_DF,
    SEED,
    result_dir,
)
from representation_utils import (
    centered_subspace,
    load_indices,
    load_manifest,
    load_molecular_reference,
    save_representation,
)


OUTPUT = result_dir("03_pseudotime_representations")
REPRESENTATIONS = OUTPUT / "representations"
PCA = result_dir("02_clustering_representations") / "pca"


def collapsed_cell_type(cell_population: str) -> str:
    if cell_population.startswith("TEMRA"):
        return "TEMRA"
    if cell_population.startswith("TEM"):
        return "TEM"
    if cell_population.startswith("TCM"):
        return "TCM"
    if cell_population.startswith("TN"):
        return "TN"
    if cell_population.startswith("nTreg"):
        return "nTreg"
    return "Other"


def load_scores(view_id: str, expected_cells: np.ndarray) -> np.ndarray:
    bundle = np.load(PCA / f"{view_id}.npz", allow_pickle=False)
    observed_cells = bundle["cell_id"].astype(str)
    if not np.array_equal(observed_cells, expected_cells):
        raise ValueError(f"PCA cells are misaligned for {view_id}")
    return bundle["scores"].astype(np.float32)


def diffusion_pseudotime(scores: np.ndarray, root_index: int) -> np.ndarray:
    adata = ad.AnnData(X=scores)
    sc.pp.neighbors(
        adata,
        n_neighbors=N_NEIGHBORS,
        use_rep="X",
        metric="cosine",
        random_state=SEED + 3_100,
    )
    sc.tl.diffmap(adata, n_comps=15, random_state=SEED + 3_200)
    adata.uns["iroot"] = int(root_index)
    sc.tl.dpt(adata, n_dcs=10)
    pseudotime = np.asarray(adata.obs["dpt_pseudotime"], dtype=np.float64)
    finite = np.isfinite(pseudotime)
    if not finite.all() or np.ptp(pseudotime) <= 0:
        raise ValueError("Diffusion pseudotime is incomplete or constant")
    pseudotime = (pseudotime - pseudotime.min()) / np.ptp(pseudotime)
    return pseudotime


def spline_representation(pseudotime: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spline = np.asarray(dmatrix(
        f"cr(pseudotime, df={PSEUDOTIME_SPLINE_DF}) - 1",
        {"pseudotime": pseudotime},
    ))
    basis, singular = centered_subspace(spline, PSEUDOTIME_RANK)
    return basis.T, singular


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPRESENTATIONS.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    cells, _ = load_indices()
    cell_ids = cells["cell_id"].astype(str).to_numpy()
    metadata = pd.read_csv(METADATA, dtype={"cell_id": str}).set_index("cell_id")
    metadata = metadata.reindex(cell_ids)
    if metadata[["Time_point", "Cell_population"]].isna().any().any():
        raise ValueError("Pseudotime root metadata is incomplete")
    collapsed = metadata["Cell_population"].astype(str).map(collapsed_cell_type)
    root_candidates = np.flatnonzero(
        (metadata["Time_point"].astype(str).to_numpy() == "0h")
        & (collapsed.to_numpy() == "TN")
    )
    if not len(root_candidates):
        raise ValueError("No prespecified 0 h TN root candidates")
    reference_counts = load_molecular_reference()
    reference_totals = np.asarray(reference_counts.sum(axis=1)).ravel()
    root_index = int(root_candidates[np.argmax(reference_totals[root_candidates])])
    root_cell = cell_ids[root_index]

    view_ids = ["molecular_reference", *manifest["view_id"].astype(str).tolist()]
    summary_rows = []
    pseudotime_frames = []
    for view_id in view_ids:
        scores = load_scores(view_id, cell_ids)
        pseudotime = diffusion_pseudotime(scores, root_index)
        representation, singular = spline_representation(pseudotime)
        save_representation(
            REPRESENTATIONS / f"{view_id}.csv.gz", representation, cell_ids
        )
        summary_rows.append({
            "view_id": view_id,
            "root_cell": root_cell,
            "pseudotime_min": float(pseudotime.min()),
            "pseudotime_median": float(np.median(pseudotime)),
            "pseudotime_max": float(pseudotime.max()),
            "representation_rank": PSEUDOTIME_RANK,
            "singular_values": ";".join(str(float(value)) for value in singular),
        })
        pseudotime_frames.append(pd.DataFrame({
            "view_id": view_id,
            "cell_id": cell_ids,
            "pseudotime": pseudotime,
        }))
        print(f"{view_id}: DPT spline rank={PSEUDOTIME_RANK}", flush=True)

    pd.DataFrame(summary_rows).to_csv(OUTPUT / "03_representation_summary.csv", index=False)
    pd.concat(pseudotime_frames, ignore_index=True).to_csv(
        OUTPUT / "03_pseudotime_values.csv.gz", index=False
    )
    config = {
        "representation": "centered natural-cubic-spline subspace of independently inferred diffusion pseudotime",
        "method": "scanpy diffusion map plus DPT",
        "spline_df": PSEUDOTIME_SPLINE_DF,
        "rank": PSEUDOTIME_RANK,
        "neighbors": N_NEIGHBORS,
        "diffusion_components": 15,
        "dpt_components": 10,
        "root_rule": "highest-reference-UMI cell among prespecified 0 h TN cells",
        "root_cell": root_cell,
        "root_reused_across_views": True,
        "published_pseudotime_used": False,
    }
    (OUTPUT / "03_manifest.json").write_text(json.dumps(config, indent=2) + "\n")
    (OUTPUT / "_SUCCESS").write_text("validated\n")


if __name__ == "__main__":
    main()
