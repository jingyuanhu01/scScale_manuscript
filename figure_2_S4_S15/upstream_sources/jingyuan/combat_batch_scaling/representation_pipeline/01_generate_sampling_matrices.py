#!/usr/bin/env python3
"""Create fixed-10k COMBAT participant-mixture matrices for representations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


PROJECT = Path(os.environ["SCSCALE_PROJECT"])
WORK = PROJECT / "jingyuan/combat_batch_scaling"
PIPELINE = WORK / "representation_pipeline"
SOURCE = PROJECT / "data/COMBAT_CITESeq/COMBAT-CITESeq-DATA.h5ad"
SAMPLE_MANIFEST = WORK / "manifests/sample_manifest.tsv"
PREVIOUS = WORK / "manifests/reused_cell_selections"
OUTPUT = WORK / "outputs/02_fixed10k_representation_bank/01_sampling_matrices"
MANIFEST = OUTPUT / "01_sampling_manifest.tsv"

GRID = (4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 100)
REPLICATES = 10
TOTAL_CELLS = 10_000
CORE_MIN_CELLS = 2_500
SEED_BASE = 20260815
PREVIOUS_LEVELS = {4, 8, 16, 32, 64, 100}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def design() -> pd.DataFrame:
    rows = []
    for n_participants in GRID:
        for replicate in range(1, REPLICATES + 1):
            view_id = f"D{n_participants:03d}_rep{replicate:02d}"
            rows.append(
                {
                    "manifest_index": len(rows),
                    "sample_id": view_id,
                    "view_id": view_id,
                    "n_participants": n_participants,
                    "replicate": replicate,
                    "n_cells": TOTAL_CELLS,
                    "n_genes": 20_615,
                    "n_adt": 192,
                    "seed": SEED_BASE + n_participants * 100_003 + replicate * 1_009,
                    # Compatibility field for the previously validated method scripts.
                    # The COMBAT I/O layer removes it from output metadata.
                    "rho": 1.0,
                    "matrix_file": str(OUTPUT / "matrices" / f"{view_id}.h5ad"),
                    "sampling_metadata_file": str(
                        OUTPUT / "metadata" / f"{view_id}.json"
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_design() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "matrices").mkdir(exist_ok=True)
    (OUTPUT / "metadata").mkdir(exist_ok=True)
    table = design()
    temporary = MANIFEST.with_suffix(".tsv.tmp")
    table.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, MANIFEST)
    with (OUTPUT / "01_sampling_design.json").open("w") as handle:
        json.dump(
            {
                "participant_grid": list(GRID),
                "replicates": REPLICATES,
                "total_cells_per_view": TOTAL_CELLS,
                "n_views": len(table),
                "core_min_cells": CORE_MIN_CELLS,
                "seed_base": SEED_BASE,
                "source_h5ad": str(SOURCE),
                "participant_unit": "one highest-depth biological sample per participant",
                "reuse_rule": "reuse exact prior cell lists for D=4,8,16,32,64,100",
            },
            handle,
            indent=2,
        )
    print(f"Wrote {MANIFEST} with {len(table)} views", flush=True)


def backed_rows(layer, rows: np.ndarray) -> sparse.csr_matrix:
    result = layer[rows, :]
    if not sparse.issparse(result):
        result = sparse.csr_matrix(result)
    return result.tocsr()


def sample_indices(
    rng: np.random.Generator,
    pools: dict[str, np.ndarray],
    participants: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    base, remainder = divmod(TOTAL_CELLS, len(participants))
    extra = (
        set(rng.choice(participants, size=remainder, replace=False).tolist())
        if remainder
        else set()
    )
    selected_indices = []
    selected_participants = []
    for participant in participants:
        n_take = base + int(participant in extra)
        picked = rng.choice(pools[participant], size=n_take, replace=False)
        selected_indices.append(picked)
        selected_participants.append(np.repeat(participant, n_take))
    indices = np.concatenate(selected_indices)
    labels = np.concatenate(selected_participants)
    order = np.argsort(indices)
    return indices[order], labels[order]


def atomic_write_h5ad(adata: ad.AnnData, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    network_temporary = destination.with_suffix(".h5ad.tmp")
    scratch = Path(os.environ.get("TMPDIR", "/tmp"))
    with tempfile.TemporaryDirectory(prefix="combat_fixed10k_", dir=scratch) as temporary:
        local_path = Path(temporary) / destination.name
        adata.write_h5ad(local_path, compression="lzf")
        shutil.copyfile(local_path, network_temporary)
    os.replace(network_temporary, destination)


def load_existing_cells(view_id: str) -> pd.DataFrame | None:
    path = PREVIOUS / view_id / "cells.tsv.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Required saved cell selection is missing: {path}")
    cells = pd.read_csv(path, sep="\t")
    required = {"cell_index", "cell_id", "participant_id", "sample_id"}
    if len(cells) != TOTAL_CELLS or not required.issubset(cells.columns):
        raise ValueError(f"Invalid prior cell table: {path}")
    return cells


def materialize(manifest_index: int, overwrite: bool) -> None:
    table = pd.read_csv(MANIFEST, sep="\t")
    if manifest_index < 0 or manifest_index >= len(table):
        raise IndexError(f"manifest_index must be in 0..{len(table) - 1}")
    row = table.iloc[manifest_index]
    if int(row["manifest_index"]) != manifest_index:
        raise ValueError("Manifest row order and manifest_index disagree")
    destination = Path(row["matrix_file"])
    metadata_path = Path(row["sampling_metadata_file"])
    if destination.is_file() and metadata_path.is_file() and not overwrite:
        existing = ad.read_h5ad(destination, backed="r")
        shape = existing.shape
        has_adt = "ADT_counts" in existing.obsm
        existing.file.close()
        if shape == (TOTAL_CELLS, int(row["n_genes"])) and has_adt:
            print(f"Already complete: {destination}", flush=True)
            return
        raise ValueError(f"Existing output failed validation: {destination}")

    samples = pd.read_csv(SAMPLE_MANIFEST, sep="\t")
    samples = samples.sort_values(
        ["participant_id", "cells", "sample_id"], ascending=[True, False, True]
    )
    core = samples.drop_duplicates("participant_id", keep="first")
    core = core[core["cells"] >= CORE_MIN_CELLS].sort_values("participant_id")
    if len(core) != 109:
        raise ValueError(f"Expected 109 core participants, found {len(core)}")

    adata = ad.read_h5ad(SOURCE, backed="r")
    obs_sample = adata.obs["scRNASeq_sample_ID"].astype(str).to_numpy()
    obs_participant = adata.obs["COMBAT_ID"].astype(str).to_numpy()
    selected_samples = dict(zip(core["participant_id"], core["sample_id"]))
    pools = {}
    for participant, sample_id in selected_samples.items():
        indices = np.flatnonzero(
            (obs_participant == participant) & (obs_sample == sample_id)
        )
        if len(indices) < CORE_MIN_CELLS:
            raise ValueError(f"Insufficient cells for {participant}/{sample_id}")
        pools[participant] = indices

    n_participants = int(row["n_participants"])
    reused_prior_cells = False
    prior = (
        load_existing_cells(str(row["view_id"]))
        if n_participants in PREVIOUS_LEVELS
        else None
    )
    if prior is not None:
        indices = prior["cell_index"].to_numpy(dtype=np.int64)
        participant_labels = prior["participant_id"].astype(str).to_numpy()
        sample_labels = prior["sample_id"].astype(str).to_numpy()
        participants = sorted(np.unique(participant_labels).tolist())
        reused_prior_cells = True
        retry = 0
        full = backed_rows(adata.layers["raw"], indices)
    else:
        rng = np.random.default_rng(int(row["seed"]))
        participants = sorted(
            rng.choice(core["participant_id"].tolist(), size=n_participants, replace=False).tolist()
        )
        for retry in range(21):
            indices, participant_labels = sample_indices(rng, pools, participants)
            sample_labels = np.asarray(
                [selected_samples[value] for value in participant_labels], dtype=str
            )
            full = backed_rows(adata.layers["raw"], indices)
            feature_types = adata.var["feature_types"].astype(str).to_numpy()
            rna_columns = np.flatnonzero(feature_types == "Gene Expression")
            adt_columns = np.flatnonzero(feature_types == "Antibody Capture")
            rna_total = np.asarray(full[:, rna_columns].sum(axis=1)).ravel()
            adt_total = np.asarray(full[:, adt_columns].sum(axis=1)).ravel()
            if np.all(rna_total > 0) and np.all(adt_total > 0):
                break
            print(
                f"{row['view_id']}: retry {retry + 1}; "
                f"zero RNA={np.count_nonzero(rna_total <= 0)}, "
                f"zero ADT={np.count_nonzero(adt_total <= 0)}",
                flush=True,
            )
        else:
            raise RuntimeError("Could not sample a view without zero-library cells")

    feature_types = adata.var["feature_types"].astype(str).to_numpy()
    rna_columns = np.flatnonzero(feature_types == "Gene Expression")
    adt_columns = np.flatnonzero(feature_types == "Antibody Capture")
    rna = full[:, rna_columns].tocsr().astype(np.int32)
    adt_counts = full[:, adt_columns].tocsr().astype(np.int32)
    if rna.shape != (TOTAL_CELLS, 20_615) or adt_counts.shape != (TOTAL_CELLS, 192):
        raise ValueError(f"Unexpected RNA/ADT shapes: {rna.shape}, {adt_counts.shape}")
    if len(participants) != n_participants:
        raise ValueError("Participant count does not match design")

    obs = adata.obs.iloc[indices].copy()
    obs.index = pd.Index(adata.obs_names[indices].astype(str), name="cell_id")
    if not obs.index.is_unique:
        raise ValueError("Sampled cell identifiers are not unique")
    var = adata.var.iloc[rna_columns].copy()
    var.index = pd.Index(adata.var_names[rna_columns].astype(str), name="gene")
    if not var.index.is_unique:
        raise ValueError("RNA gene identifiers are not unique")
    var["gene_symbol"] = var.index.astype(str)
    var["ensembl_id"] = var["gene_ids"].astype(str).str.split(".").str[0]

    sampled = ad.AnnData(X=rna, obs=obs, var=var)
    sampled.obsm["ADT_counts"] = adt_counts
    sampled.uns["ADT_feature_names"] = adata.var_names[adt_columns].astype(str).to_numpy()
    sampled.uns["fixed10k_sampling"] = {
        "view_id": str(row["view_id"]),
        "manifest_index": manifest_index,
        "n_participants": n_participants,
        "replicate": int(row["replicate"]),
        "seed": int(row["seed"]),
        "total_cells": TOTAL_CELLS,
        "participants": participants,
        "reused_prior_cells": reused_prior_cells,
        "library_retry": retry,
    }
    atomic_write_h5ad(sampled, destination)

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        **sampled.uns["fixed10k_sampling"],
        "matrix_file": str(destination),
        "matrix_md5": md5(destination),
        "rna_shape": list(rna.shape),
        "adt_shape": list(adt_counts.shape),
        "rna_nnz": int(rna.nnz),
        "adt_nnz": int(adt_counts.nnz),
        "participant_cell_counts": {
            str(key): int(value)
            for key, value in pd.Series(participant_labels)
            .value_counts()
            .sort_index()
            .items()
        },
        "sample_ids": sorted(np.unique(sample_labels).tolist()),
        "source_h5ad": str(SOURCE),
    }
    temporary_metadata = metadata_path.with_suffix(".json.tmp")
    with temporary_metadata.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    os.replace(temporary_metadata, metadata_path)
    adata.file.close()
    print(
        f"Saved {destination}: RNA={rna.shape}, ADT={adt_counts.shape}, "
        f"participants={n_participants}, reused_prior={reused_prior_cells}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-design", action="store_true")
    parser.add_argument("--manifest-index", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.write_design:
        write_design()
    elif args.manifest_index is not None:
        materialize(args.manifest_index, args.overwrite)
    else:
        parser.error("Choose --write-design or --manifest-index")


if __name__ == "__main__":
    main()
