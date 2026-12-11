#!/usr/bin/env python3
"""Generate COMBAT matrices for cell scaling at five fixed participant counts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(os.environ["SCSCALE_PROJECT"])
CELL_GRID = (500, 1_000, 2_000, 4_000, 8_000)
BATCH_GRID = (1, 2, 4, 8, 16)
REPLICATES = 20
PLAN_SEED = 20260819
RNA_FEATURES = 20_615
ADT_FEATURES = 192


def paths(root: Path) -> dict[str, Path]:
    work = root / "jingyuan/combat_batch_scaling"
    output = work / "outputs/05_fixed_batch_cell_curves/01_sampling_matrices"
    return {
        "source": root / "data/COMBAT_CITESeq/COMBAT-CITESeq-DATA.h5ad",
        "sample_manifest": work / "manifests/sample_manifest.tsv",
        "output": output,
        "matrices": output / "matrices",
        "metadata": output / "metadata",
        "success": output / "replicate_success",
        "manifest": output / "01_sampling_manifest.tsv",
        "eligible": output / "01_eligible_participants.tsv",
        "plan": output / "01_participant_plan.tsv",
        "design": output / "01_sampling_design.json",
    }


def atomic_table(table: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    table.to_csv(temporary, sep="\t", index=False)
    os.replace(temporary, destination)


def eligible_participants(path: Path) -> pd.DataFrame:
    samples = pd.read_csv(path, sep="\t").sort_values(
        ["participant_id", "cells", "sample_id"], ascending=[True, False, True]
    )
    eligible = samples.drop_duplicates("participant_id", keep="first")
    eligible = eligible[eligible["cells"] >= 8_000].sort_values("participant_id").reset_index(drop=True)
    if len(eligible) != 32:
        raise ValueError(f"Expected 32 eligible participants, found {len(eligible)}")
    return eligible


def make_candidate_orders(participants: list[str], rng: np.random.Generator) -> list[list[str]]:
    subsets: list[list[str]] = []
    for _ in range(REPLICATES // 2):
        permutation = rng.permutation(participants)
        subsets.extend([permutation[:16].tolist(), permutation[16:].tolist()])

    remaining = [set(values) for values in subsets]
    orders = [[] for _ in subsets]
    counts = Counter({participant: 0 for participant in participants})
    for _position in range(16):
        for row_index in rng.permutation(len(subsets)):
            candidates = list(remaining[row_index])
            minimum = min(counts[value] for value in candidates)
            choices = [value for value in candidates if counts[value] == minimum]
            chosen = str(rng.choice(choices))
            orders[row_index].append(chosen)
            remaining[row_index].remove(chosen)
            counts[chosen] += 1
    return orders


def prefix_score(orders: list[list[str]], participants: list[str]) -> tuple[int, ...]:
    ranges = []
    for batch_count in BATCH_GRID:
        counts = Counter(value for order in orders for value in order[:batch_count])
        values = [counts.get(participant, 0) for participant in participants]
        ranges.append(max(values) - min(values))
    return tuple(ranges)


def balanced_orders(participants: list[str], rng: np.random.Generator) -> tuple[list[list[str]], tuple[int, ...], int]:
    best_orders = None
    best_score = None
    best_attempt = 0
    for attempt in range(1, 2_001):
        orders = make_candidate_orders(participants, rng)
        score = prefix_score(orders, participants)
        if best_score is None or score < best_score:
            best_orders, best_score, best_attempt = orders, score, attempt
        if score <= (1, 1, 1, 1, 0):
            break
    if best_orders is None or best_score is None:
        raise RuntimeError("Participant-plan search failed")
    return best_orders, best_score, best_attempt


def make_design(root: Path) -> None:
    p = paths(root)
    for key in ("output", "matrices", "metadata", "success"):
        p[key].mkdir(parents=True, exist_ok=True)
    eligible = eligible_participants(p["sample_manifest"])
    participants = eligible["participant_id"].astype(str).tolist()
    sample_map = dict(zip(eligible["participant_id"].astype(str), eligible["sample_id"].astype(str)))
    source_map = dict(zip(eligible["participant_id"].astype(str), eligible["source"].astype(str)))
    rng = np.random.default_rng(PLAN_SEED)
    frozen = Path(__file__).parent / "frozen_design/01_participant_plan.tsv"
    saved = pd.read_csv(frozen, sep="\t").sort_values(["replicate", "position"])
    orders = [g.participant_id.astype(str).tolist() for _, g in saved.groupby("replicate", sort=True)]
    score, attempt = prefix_score(orders, participants), "frozen manuscript plan"

    plan_rows = []
    for replicate, order in enumerate(orders, start=1):
        for position, participant in enumerate(order, start=1):
            plan_rows.append({
                "replicate": replicate,
                "position": position,
                "participant_id": participant,
                "sample_id": sample_map[participant],
                "source": source_map[participant],
                "cell_seed": PLAN_SEED + replicate * 1_000_003 + position * 10_007,
            })
    plan = pd.DataFrame(plan_rows)

    rows = []
    for replicate in range(1, REPLICATES + 1):
        for batch_count in BATCH_GRID:
            for n_cells in CELL_GRID:
                view_id = f"FB_B{batch_count:02d}_n{n_cells:05d}_rep{replicate:02d}"
                rows.append({
                    "manifest_index": len(rows),
                    "replicate": replicate,
                    "n_participants": batch_count,
                    "n_cells": n_cells,
                    "view_id": view_id,
                    "n_genes": RNA_FEATURES,
                    "n_adt": ADT_FEATURES,
                    "matrix_file": str(p["matrices"] / f"{view_id}.h5ad"),
                    "sampling_metadata_file": str(p["metadata"] / f"{view_id}.json"),
                })
    manifest = pd.DataFrame(rows)
    if len(manifest) != 500 or manifest["view_id"].nunique() != 500:
        raise AssertionError("Expected 500 unique matrices")

    atomic_table(eligible, p["eligible"])
    atomic_table(plan, p["plan"])
    atomic_table(manifest, p["manifest"])
    design = {
        "cell_grid": list(CELL_GRID), "participant_grid": list(BATCH_GRID),
        "replicates": REPLICATES, "matrices": len(manifest),
        "eligible_participants": len(eligible), "plan_seed": PLAN_SEED,
        "balance_range_by_B": dict(zip(map(str, BATCH_GRID), score)),
        "plan_search_attempt": attempt,
        "nesting": {"participants_within_replicate": True, "cells_within_fixed_B": True},
    }
    temporary = p["design"].with_suffix(".json.tmp")
    temporary.write_text(json.dumps(design, indent=2))
    os.replace(temporary, p["design"])
    print(f"Wrote {len(manifest)}-matrix design; prefix balance ranges={score}")


def backed_rows(layer, rows: np.ndarray) -> sparse.csr_matrix:
    result = layer[np.sort(rows), :]
    if not sparse.issparse(result):
        result = sparse.csr_matrix(result)
    return result.tocsr()


def choose_nonzero_cells(adata, pool, n_take, seed, rna_columns, adt_columns):
    rng = np.random.default_rng(seed)
    for _ in range(50):
        candidate = rng.choice(pool, size=n_take, replace=False).astype(np.int64)
        full = backed_rows(adata.layers["raw"], candidate)
        if np.all(np.asarray(full[:, rna_columns].sum(axis=1)).ravel() > 0) and np.all(
            np.asarray(full[:, adt_columns].sum(axis=1)).ravel() > 0
        ):
            return candidate
    raise RuntimeError(f"Could not sample {n_take} nonzero-library cells")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def remove_unused_categories(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.select_dtypes(include="category").columns:
        frame[column] = frame[column].cat.remove_unused_categories()
    return frame


def write_view(adata, source_path, row, indices, participants, counts, overwrite):
    destination = Path(row["matrix_file"])
    metadata_path = Path(row["sampling_metadata_file"])
    if destination.exists() and metadata_path.exists() and not overwrite:
        existing = ad.read_h5ad(destination, backed="r")
        valid = existing.shape == (int(row["n_cells"]), RNA_FEATURES) and existing.obsm["ADT_counts"].shape == (int(row["n_cells"]), ADT_FEATURES)
        existing.file.close()
        if valid:
            print(f"Already complete: {destination}")
            return
        raise ValueError(f"Existing matrix failed validation: {destination}")

    indices = np.sort(np.asarray(indices, dtype=np.int64))
    feature_types = adata.var["feature_types"].astype(str).to_numpy()
    rna_columns = np.flatnonzero(feature_types == "Gene Expression")
    adt_columns = np.flatnonzero(feature_types == "Antibody Capture")
    full = backed_rows(adata.layers["raw"], indices)
    rna = full[:, rna_columns].tocsr().astype(np.int32)
    adt_counts = full[:, adt_columns].tocsr().astype(np.int32)
    obs = remove_unused_categories(adata.obs.iloc[indices].copy())
    obs.index = pd.Index(adata.obs_names[indices].astype(str), name="cell_id")
    var = adata.var.iloc[rna_columns].copy()
    var.index = pd.Index(adata.var_names[rna_columns].astype(str), name="gene")
    var["gene_symbol"] = var.index.astype(str)
    var["ensembl_id"] = var["gene_ids"].astype(str).str.split(".").str[0]
    sampled = ad.AnnData(X=rna, obs=obs, var=var)
    sampled.obsm["ADT_counts"] = adt_counts
    sampled.uns["ADT_feature_names"] = adata.var_names[adt_columns].astype(str).to_numpy()
    sampled.uns["fixed_batch_sampling"] = {
        "view_id": str(row["view_id"]), "replicate": int(row["replicate"]),
        "n_cells": int(row["n_cells"]), "n_participants": int(row["n_participants"]),
        "participants": participants, "participant_cell_counts": counts,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    network_temporary = destination.with_suffix(".h5ad.tmp")
    with tempfile.TemporaryDirectory(prefix="combat_fixed_batch_", dir=os.environ.get("TMPDIR", "/tmp")) as temporary_dir:
        local_path = Path(temporary_dir) / destination.name
        sampled.write_h5ad(local_path, compression="lzf")
        shutil.copyfile(local_path, network_temporary)
    os.replace(network_temporary, destination)
    summary = {**sampled.uns["fixed_batch_sampling"], "matrix_file": str(destination), "matrix_md5": md5(destination), "source_h5ad": str(source_path)}
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True))
    os.replace(temporary, metadata_path)
    print(f"Saved {row['view_id']}")


def minimum_batch_for_position(position: int) -> int:
    return next(batch_count for batch_count in BATCH_GRID if position <= batch_count)


def materialize_replicate(root: Path, replicate_index: int, overwrite: bool) -> None:
    p = paths(root)
    replicate = replicate_index + 1
    manifest = pd.read_csv(p["manifest"], sep="\t")
    plan = pd.read_csv(p["plan"], sep="\t")
    views = manifest[manifest["replicate"] == replicate].sort_values(["n_participants", "n_cells"])
    trajectory = plan[plan["replicate"] == replicate].sort_values("position")
    if len(views) != 25 or len(trajectory) != 16:
        raise ValueError("Invalid replicate design")

    adata = ad.read_h5ad(p["source"], backed="r")
    feature_types = adata.var["feature_types"].astype(str).to_numpy()
    rna_columns = np.flatnonzero(feature_types == "Gene Expression")
    adt_columns = np.flatnonzero(feature_types == "Antibody Capture")
    obs_sample = adata.obs["scRNASeq_sample_ID"].astype(str).to_numpy()
    obs_participant = adata.obs["COMBAT_ID"].astype(str).to_numpy()
    selected = {}
    for record in trajectory.itertuples(index=False):
        pool = np.flatnonzero((obs_participant == str(record.participant_id)) & (obs_sample == str(record.sample_id)))
        min_batch = minimum_batch_for_position(int(record.position))
        n_take = int(np.ceil(max(CELL_GRID) / min_batch))
        selected[str(record.participant_id)] = choose_nonzero_cells(
            adata, pool, n_take, int(record.cell_seed), rna_columns, adt_columns
        )

    order = trajectory["participant_id"].astype(str).tolist()
    for _, row in views.iterrows():
        batch_count, n_cells = int(row["n_participants"]), int(row["n_cells"])
        participants = order[:batch_count]
        quotient, remainder = divmod(n_cells, batch_count)
        allocations = [quotient + (position < remainder) for position in range(batch_count)]
        indices = np.concatenate([selected[participant][:allocation] for participant, allocation in zip(participants, allocations)])
        counts = {participant: int(allocation) for participant, allocation in zip(participants, allocations)}
        write_view(adata, p["source"], row, indices, participants, counts, overwrite)
    adata.file.close()
    marker = p["success"] / f"replicate_{replicate:02d}.done"
    marker.touch()
    print(f"Completed replicate {replicate}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write-design", action="store_true")
    parser.add_argument("--replicate-index", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.write_design:
        make_design(args.root.resolve())
    elif args.replicate_index is not None:
        if args.replicate_index < 0 or args.replicate_index >= REPLICATES:
            parser.error("--replicate-index must be in 0..19")
        materialize_replicate(args.root.resolve(), args.replicate_index, args.overwrite)
    else:
        parser.error("Choose --write-design or --replicate-index")


if __name__ == "__main__":
    main()
