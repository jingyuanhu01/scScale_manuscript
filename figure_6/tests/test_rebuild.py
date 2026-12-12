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
from importlib import import_module
prepare = import_module("02_prepare")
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
        self.assertEqual(protocol["common_prefix"], [])
        self.assertEqual(protocol["common_prefix_cells"], 0)
        self.assertEqual(protocol["policy_plan_cells"], 500000)
        self.assertEqual(int(plan.total_cells.sum()), 500000)
        self.assertTrue(plan.batch_id.is_unique)
        self.assertEqual(int(chosen.sum()), 500000)
        self.assertTrue(np.all(chosen <= q.candidate_cells.to_numpy()))
        self.assertFalse(np.any(chosen[~q.identity_training_allowed.to_numpy()]))

    def test_online_starts_at_pilot_and_spends_full_policy_budget(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        online = import_module("07_online_training")
        created = []
        class Runtime:
            def __init__(self, *args):
                self.n0 = self.n = 2
                self.events = []; self.used_actions = set(); self.steps = 0
                self.taken = np.array([0]); self.counts = np.array([0])
                self.available = np.array([500000]); self.allowed_pair_mask = np.array([True])
                self.model = SimpleNamespace(state_dict=lambda: {})
                created.append(self)
            def freeze_features(self):
                self.freeze_at = (self.n - self.n0, self.steps)
                self.fixed_features = torch.zeros((1, 1))
            def initialize_menu(self):
                self.cost = np.array([500000])
                self.catalog = pd.DataFrame({'batch_id': ['synthetic']})
            def select_bundle(self, method):
                assert self.freeze_at == (0, 0) and self.steps == 0 and not self.events
                return 0, 1.
            def acquire_bundle(self, action):
                self.n += 500000; self.taken[:] = 500000; self.counts[:] = 500000
                self.events.append({'batch_id': 'synthetic', 'cells': 500000})
                self.used_actions.add(action)
            def reset_new_batch(self, rows):
                self.new_batch = SimpleNamespace(exposure=np.array([10]))
            def train_step(self, rows):
                self.steps += 1
                return 1.
            def snapshot(self): return {}
        class Evaluator:
            def __init__(self, rt): pass
            def compute(self, rt, out, budget, *args, **kwargs):
                return [{'added_cells': budget, 'group': 'all'}], out / 'unused.npz'
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory); (work/'fit').mkdir(); (work/'config').mkdir()
            (work/'fit/ITERATIVE_PLAN.csv').write_text('synthetic plan')
            (work/'config/architecture.json').write_text('{}')
            runtime = SimpleNamespace(Runtime=Runtime, CFG={'common_prefix': [], 'common_prefix_cells': 0},
                H=work/'config', atomic_save=lambda path, value: torch.save(value, path))
            metrics = SimpleNamespace(Evaluator=Evaluator, reference=lambda: None)
            with patch.dict(sys.modules, {'runtime': runtime, 'metrics': metrics}), \
                 patch.object(torch, 'set_num_threads'), patch.object(torch, 'set_num_interop_threads'), \
                 contextlib.redirect_stdout(io.StringIO()):
                online.run(work, 'PRnet', 'iterative')
            final = torch.load(work/'runs/seed_0/PRnet_iterative/model.pt', weights_only=False)
            self.assertEqual(created[0].freeze_at, (0, 0))
            self.assertEqual(created[0].steps, 40000)
            self.assertEqual(final['shared_prefix_cells'], 0)
            self.assertEqual(final['policy_cells'], 500000)


if __name__ == "__main__":
    unittest.main()
