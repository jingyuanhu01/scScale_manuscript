"""Redraw the four source blocks of Figure S3 without running experiments."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "source"
JOBS = [
    ("umi_DOGMA_dense_sensitivity_20261207_v1/joint_RMT_fit_v1/plot_candidate_K.py",
     "umi_DOGMA_dense_sensitivity_20261207_v1/joint_RMT_fit_v1/Figure1_separate_RMT_fits_K_nats", "S3_ABC"),
    ("manuscript_integration_20261207_approved_summary/plot_fig2_nats.py",
     "manuscript_integration_20261207_approved_summary/Figure_S6_2_nats", "S3_DEF"),
    ("manuscript_integration_20261207_approved_summary/plot_fig3_nats.py",
     "manuscript_integration_20261207_approved_summary/Figure_S6_3_nats", "S3_G"),
    ("sensitivity_illustration_20261207/plot.py",
     "sensitivity_illustration_20261207/cell_number_sensitivity_illustration", "S3_H"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    destination = args.out.resolve()
    if destination == SOURCE or SOURCE in destination.parents or destination in SOURCE.parents:
        parser.error("Choose an output outside the frozen source tree")
    subprocess.run([sys.executable, str(PACKAGE / "verify.py")], check=True)
    destination.mkdir(parents=True, exist_ok=False)
    work = destination / "work"
    shutil.copytree(SOURCE, work)
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
                       MPLCONFIGDIR=str(destination / "mpl"),
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for script, output, label in JOBS:
        subprocess.run([sys.executable, str(work / script)], cwd=work,
                       env=environment, check=True)
        for suffix in (".pdf", ".png", ".svg"):
            result = work / (output + suffix)
            if result.is_file():
                shutil.copy2(result, destination / (label + suffix))
        if not (destination / (label + ".pdf")).is_file():
            raise FileNotFoundError(label + ".pdf")
    print("Figure S3 source blocks: " + str(destination))


if __name__ == "__main__":
    main()
