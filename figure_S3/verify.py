"""Check source identities, the plotted design, and calibrated RMT predictions."""
import csv
import hashlib
import json
import math
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE / "source"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    with (PACKAGE / "SOURCE_MANIFEST.tsv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream, delimiter="\t"))
    assert len({r["package_path"] for r in manifest}) == len(manifest)
    for row in manifest:
        actual = hashlib.sha256((PACKAGE / row["package_path"]).read_bytes()).hexdigest()
        assert actual == row["sha256"], row["package_path"]
    dense = SOURCE / "umi_DOGMA_dense_sensitivity_20261207_v1"
    design = json.loads((dense / "protocol.json").read_text())
    fitted = rows(dense / "results/per_depth_fits.csv")
    assert len(fitted) == 12
    assert sorted(float(r["retention"]) for r in fitted) == design["dense_retentions"]
    assert design["replicates"] == 80 and design["rank"] == 3
    gaussian = json.loads((SOURCE / "real_gaussian_CA_20261205_v1/protocol.json").read_text())
    assert gaussian["replicates"] == 40 and gaussian["primary_rank"] == 3
    assert max(gaussian["n"]) == 128000 and len(gaussian["added_variance"]) == 11
    predicted = SOURCE / "rmt_real_gaussian_prediction_20261206_v1/results"
    calibration = json.loads((predicted / "TRAIN_CALIBRATION.json").read_text())
    theta, signals, tau, p = (calibration[k] for k in ("theta_Y", "signal_variances", "tau", "p"))
    assert len(theta) == len(signals) == 3 and p == 1902
    curves = rows(predicted / "predicted_curves.csv")
    assert len(curves) == 2 * 11 * len(gaussian["n"])
    for row in curves:
        n, variance = float(row["n"]), float(row["v"])
        q_train = [signal / (tau + variance) for signal in signals]
        q_test = q_train if row["mode"] == "matched" else [signal / tau for signal in signals]
        information = 0.0
        for a, b, t in zip(q_train, q_test, theta):
            eta = max(a * a - p / n, 0.0) / (a * (a + p / n))
            psi = b * eta / (1 + b * eta)
            information -= .5 * math.log1p(-psi * t)
        # Historical result tables are in bits; publication drawing scripts
        # convert them back to nats. Do not reinterpret their stored units.
        assert math.isclose(information / math.log(2), float(row["I_RMT"]), rel_tol=1e-11, abs_tol=1e-11)
    print(f"{len(manifest)} archived file hashes: PASS")
    print("DOGMA: 12 depths, rank 3, 80 repeats; PBMC: 11 noise levels, 40 repeats: PASS")
    print(f"All {len(curves)} calibrated RMT predictions and historical bits-to-nats convention: PASS")


if __name__ == "__main__":
    main()
