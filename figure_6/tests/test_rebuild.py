"""Synthetic invariants only: no Tahoe download, fitting, inference or training."""

from pathlib import Path
import contextlib, io, json, os, sys, tempfile, unittest
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "third_party")]
import prepare
from optimizer import Problem, knapsack


class RebuildTests(unittest.TestCase):
    def test_normalization_limits(self):
        x = np.array([[4, 0, 6], [0, 0, 0]])
        got = prepare.normalize(x, 1.0, np.random.default_rng(8))
        np.testing.assert_allclose(
            got, np.log1p([[4000, 0, 6000], [0, 0, 0]]), rtol=1e-6
        )
        np.testing.assert_array_equal(
            prepare.normalize(x, 0.0, np.random.default_rng(8)), np.zeros((2, 3))
        )

    def test_hash_is_order_independent_for_sets(self):
        self.assertEqual(prepare.uid_digest(["b", "a"]), prepare.uid_digest(["a", "b"]))
        self.assertNotEqual(prepare.uid_digest(["a"]), prepare.uid_digest(["a", "b"]))

    def test_raw_marker_and_encoder_gene_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            config = base / "config"
            config.mkdir()
            data = base / "tahoe"
            (data / "data").mkdir(parents=True)
            work = base / "work"
            (work / "metadata").mkdir(parents=True)
            pd.DataFrame({"token_id": [2, 3]}).to_csv(config / "genes.csv", index=False)
            pd.DataFrame({"token_id": [2, 3, 4]}).to_csv(
                config / "encoder_genes.csv", index=False
            )
            uids = ["plate6|s|a|line", "plate6|s|b|line"]
            pd.DataFrame(
                {
                    "cell_uid": uids,
                    "row": [0, 1],
                    "control": [True, False],
                    "tscp_count": [10, 5],
                }
            ).to_parquet(work / "metadata/targets.parquet", index=False)
            table = pa.table(
                {
                    "plate": ["plate6"] * 3,
                    "sample": ["s"] * 3,
                    "BARCODE_SUB_LIB_ID": ["a", "b", "not_selected"],
                    "cell_line_id": ["line"] * 3,
                    "genes": [[1, 2, 4], [1, 3], [1, 2]],
                    "expressions": [[-2, 4, 6], [-2, 5], [-2, 9]],
                }
            )
            pq.write_table(table, data / "data/train-0000.parquet")
            original = prepare.CONFIG
            prepare.CONFIG = config
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare.extract(data, work)
            finally:
                prepare.CONFIG = original
            np.testing.assert_array_equal(
                sparse.load_npz(work / "raw/panel_00.npz").toarray(), [[4, 0], [0, 5]]
            )
            np.testing.assert_array_equal(
                sparse.load_npz(work / "raw/controls_00.npz").toarray(), [[4, 0, 6]]
            )
            np.testing.assert_array_equal(np.load(work / "raw/rows_00.npy"), [0, 1])
            np.testing.assert_array_equal(
                np.load(work / "raw/control_rows_00.npy"), [0]
            )

    def test_exact_budget_and_capacity_guard(self):
        values, plans = knapsack([2, 3, 4], [3, 5, 6], 5)
        self.assertEqual(plans[5], [0, 1])
        self.assertEqual(values[5], 8.0)
        p = Problem(
            np.array([[2, 0], [0, 3], [4, 0]]),
            [2, 3, 4],
            [0, 0],
            [3, 3],
            [0, 1],
            [0, 1],
            [1.0, 1.0],
            2.0,
            0.0,
            0.0,
        )
        self.assertTrue(np.isfinite(p.score([0, 1])))
        self.assertEqual(p.score([0, 0]), -np.inf)
        self.assertEqual(p.score([2]), -np.inf)

    def test_frozen_design_capacity(self):
        c = ROOT / "config"
        q = pd.read_csv(c / "conditions.csv")
        a = pd.read_csv(c / "batch_allocations.csv")
        plan = pd.read_csv(c / "ITERATIVE_PLAN.csv")
        protocol = json.loads((c / "protocol.json").read_text())
        chosen = (
            a[a.batch_id.isin(plan.batch_id)]
            .groupby("pair_id")
            .cells.sum()
            .reindex(q.pair_id, fill_value=0)
            .to_numpy(copy=True)
        )
        for event in protocol["common_prefix"]:
            chosen[event["pair_id"]] += event["cells"]
        self.assertEqual(int(chosen.sum()), 500000)
        self.assertTrue(np.all(chosen <= q.candidate_cells.to_numpy()))
        self.assertFalse(np.any(chosen[~q.identity_training_allowed.to_numpy()]))


if __name__ == "__main__":
    unittest.main()
