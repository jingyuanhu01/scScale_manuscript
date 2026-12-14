"""Verify the archived Figure 5 inputs and summarize existing sampling results."""
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "scinfodesign/outputs"
FINAL = OUTPUTS / "328_sle_single_page_layout"
FIG = FINAL / "figures"
COST = OUTPUTS / "307_sle_monetary_cost_update"
TARGET_PDF = "c87b4cee374ec88defd746da5320b5f9849720a10ec683a2c2f340cbb40b9d8f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    with (ROOT / "SOURCE_MANIFEST.tsv").open(newline="") as stream:
        files = list(csv.DictReader(stream, delimiter="\t"))
    assert len({row["package_path"] for row in files}) == len(files)
    for row in files:
        assert digest(ROOT / row["package_path"]) == row["package_sha256"], row["package_path"]
    assert digest(FIG / "F5_SLE_updated.pdf") == TARGET_PDF
    print(f"{len(files)} source-derived files and reference PDF SHA256: PASS")
    cohorts = {row["design"]: row for row in table(FINAL / "TABLE_S4_PILOT_SELECTED_FULL.csv")}
    assert [(int(cohorts[name]["donors"]), int(cohorts[name]["actual_cells"]))
            for name in ("Pilot", "Selected", "Full")] == [(78, 446281), (256, 222451), (256, 1208030)]
    point, = table(FIG / "PANEL_C_SELECTED_POINT.csv")
    assert (int(point["S_cells_per_donor"]), float(point["tau_G"]), float(point["tau_L"])) == (871, .75, .60)
    assert round(float(point["U_UMI_per_cell"])) == 2127
    assert round(float(point["R_read_pairs_per_cell"])) == 8023
    assert round(float(point["cost_USD"]), 2) == 19547.59
    targets = json.loads((COST / "COST_MODEL_LOCK.json").read_text())["optimization_targets"]
    assert targets == {"global_RI": .75, "each_local_RI": .60}
    for population in ("T4_naive", "CytoT_GZMHplus", "cM"):
        assert float(point[f"predicted_RI_local_{population}"]) >= targets["each_local_RI"]
    cost_lock = json.loads((FINAL / "COST_MODEL_LOCK_USD.json").read_text())
    a, b = (cost_lock[key] for key in ("a_USD_per_effective_cell", "b_USD_per_raw_GEX_read_pair"))
    for row in table(FINAL / "MAIN_DESIGN_RESULTS_TWENTY_REPEATS.csv"):
        expected = 256 * int(row["S_cells_per_donor"]) * (a + b * float(row["R_read_pairs_per_cell"]))
        assert math.isclose(expected, float(point["cost_USD"]), abs_tol=1e-8)
        assert math.isclose(expected, float(row["cost_USD"]), abs_tol=1e-8)
    with gzip.open(COST / "REPRICED_INTEGER_CANDIDATES.csv.gz", "rt", newline="") as stream:
        eligible = (row for row in csv.DictReader(stream)
                    if (float(row["tau_G"]), float(row["tau_L"])) == (.75, .60))
        optimum = min(eligible, key=lambda row: float(row["cost_EUR"]))
    assert int(optimum["S"]) == int(point["S_cells_per_donor"])
    assert math.isclose(float(optimum["U"]), float(point["U_UMI_per_cell"]))
    assert math.isclose(float(optimum["R"]), float(point["R_read_pairs_per_cell"]))

    reference = table(COST / "de/FULL_DISCOVERIES_LOCK.csv")
    assert len(reference) == 502 and len({r["reference_id"] for r in reference}) == 502
    de = table(FINAL / "ALL_DE_METRICS.csv")
    raw = table(FINAL / "PANEL_D_MAIN_PER_REPEAT.csv")
    summary = table(FINAL / "PANEL_D_MAIN_MEAN_SD.csv")
    assert len(de) == 60 and len(raw) == 300 and len(summary) == 15
    for strategy, target in [("RMT", (76.0, 1.3)), ("Deeper", (71.7, 1.1)), ("More cells", (50.8, 1.6))]:
        arm = sorted((r for r in de if r["strategy"] == strategy), key=lambda r: int(r["repeat"]))
        assert [int(r["repeat"]) for r in arm] == list(range(20))
        assert all(int(r["n_full_discoveries"]) == len(reference) for r in arm)
        rates = [100 * int(r["n_retained"]) / len(reference) for r in arm]
        metrics = {r["metric"] for r in summary if r["strategy"] == strategy}
        assert len(metrics) == 5
        for row in (r for r in summary if r["strategy"] == strategy):
            data = sorted((r for r in raw if r["strategy"] == strategy and r["metric"] == row["metric"]),
                          key=lambda r: int(r["repeat"]))
            assert [int(r["repeat"]) for r in data] == list(range(20))
            values = [float(r["value"]) for r in data]
            if row["metric"] == "DE_recovery":
                assert all(math.isclose(v, p, abs_tol=1e-10) for v, p in zip(values, rates))
            assert math.isclose(statistics.mean(values), float(row["mean"]), abs_tol=1e-10)
            assert math.isclose(statistics.stdev(values), float(row["std"]), abs_tol=1e-10)
        mean, sd = statistics.mean(rates), statistics.stdev(rates)
        assert (round(mean, 1), round(sd, 1)) == target
        print(f"{strategy}: {mean:.4f} ± {sd:.4f}% (20 repeats, 502 reference associations)")

    panel_g = table(FIG / "PANEL_G_DISPLAY_SOURCE.csv")
    ids = {r["reference_id"] for r in panel_g}
    columns = {int(r["column"]) for r in panel_g}
    assert len(ids) == 24 and columns == set(range(10))
    assert len({(r["reference_id"], r["column"]) for r in panel_g}) == len(panel_g) == 240
    for row in panel_g:
        assert row["repeat"] == "0"
        logfc = float(row["logFC"] or "nan")
        fdr = float(row["FDR"] or "nan")
        recovered = (row["estimable"] == "True" and fdr < .05 and abs(logfc) > .5
                     and logfc * float(row["full_logFC"]) > 0)
        assert (row["retained"] == "True") == recovered
    print("Panel G: 24 associations × 10 columns, repeat 0 and all 240 recovery states: PASS")


if __name__ == "__main__":
    main()
