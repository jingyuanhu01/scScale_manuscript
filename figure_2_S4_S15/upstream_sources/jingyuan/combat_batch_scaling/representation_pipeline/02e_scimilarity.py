#!/usr/bin/env python3
"""Run the validated SCimilarity implementation with COMBAT-specific I/O."""
import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).parents[2] / "dogma_seq/pca_scaling_pipeline/02e_scimilarity.py"),
    run_name="__main__",
)
