#!/usr/bin/env python3
"""Materialize or inspect one method-specific preprocessed DOGMA-seq input."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE / "src"))

from dogma_repr.adapters import ADAPTERS, adapter_for_method  # noqa: E402
from dogma_repr.io import prepared_output_path, save_prepared  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(ADAPTERS), required=True)
    parser.add_argument("--manifest-index", type=int, required=True)
    parser.add_argument(
        "--feature-policy",
        choices=("native_independent", "fixed_full_depth"),
        default="native_independent",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Prepare and validate without saving")
    args = parser.parse_args()

    adapter = adapter_for_method(args.method)
    row, prepared = adapter.prepare(args.manifest_index, args.feature_policy)
    metadata = dict(prepared.uns["representation_preprocessing"])
    if not args.dry_run:
        destination = args.output or prepared_output_path(
            adapter.spec.method, str(row["sample_id"]), args.feature_policy
        )
        metadata = save_prepared(prepared, destination)
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
