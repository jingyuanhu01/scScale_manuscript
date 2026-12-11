from pathlib import Path
from functools import lru_cache
import os, sys, json, copy, hashlib, contextlib, io
import numpy as np, torch, pandas as pd
from models import Adapter
from sampling import NewBatchSampler, StateNewBatchSampler

WORK = Path(os.environ["FIGURE6_WORK"])
H = WORK / "config"
R = WORK / "data"
P = WORK / "pilot"
CFG = json.loads((H / "protocol.json").read_text())
CFG["seed"] = 0


def atomic_json(p, x):
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(x, indent=2))
    os.replace(q, p)


def atomic_save(p, x):
    q = p.with_suffix(".tmp")
    torch.save(x, q)
    os.replace(q, p)


@lru_cache(maxsize=64)
def array(path):
    return np.load(path, mmap_mode="r")


class BaseRuntime:
    def __init__(self, name, panel):
        self.new_batch = (
            StateNewBatchSampler() if name == "STATE" else NewBatchSampler()
        )
        self.name = name
        self.panel = panel
        self.seed = 0
        self.model_seed = CFG["data_seed"]
        self.table = pd.read_csv(H / "conditions.csv")
        self.ids = self.table.loc[self.table.eligible, "pair_id"].to_numpy()
        self.control_ids = torch.tensor(
            sorted(self.table.loc[self.table.pilot_cells > 0, "line_index"].unique()),
            dtype=torch.long,
        )
        self.li = torch.from_numpy(np.load(R / "line_index.npy"))
        self.di = torch.from_numpy(np.load(R / "drug_index.npy"))
        self.ln = self.li.numpy()
        self.dn = self.di.numpy()
        self.ctrl = torch.from_numpy(np.load(R / "controls_expression.npy"))
        self.se = torch.from_numpy(np.load(R / "controls_SE.npy"))
        self.chem = torch.from_numpy(np.load(R / "chemical.npy"))
        self.cm = self.ctrl.mean(1).numpy()
        self.query = np.random.default_rng(20261027).choice(750, 128, False)
        self.gen = torch.Generator()
        self.rng = np.random.default_rng()
        self.sel_rng = np.random.default_rng(CFG["seed"])
        self.initial_counts = np.load(R / "initial_counts.npy")
        self.available = np.load(R / "available.npy")
        self.pools = json.loads((R / "pools.json").read_text())
        self.orders = [np.load(p["order_file"]) for p in self.pools]
        self.pilot_pairs = np.load(R / "pilot_pair_ids.npy")
        self.n0 = len(self.pilot_pairs)
        self.bank = torch.empty((self.n0 + CFG["budget_cells"], 1977))
        self.bank[: self.n0] = torch.from_numpy(np.load(P / "pilot_expression.npy"))
        self.n = self.n0
        self.base_rows = {
            int(j): np.flatnonzero(self.pilot_pairs == j)
            for j in np.flatnonzero(self.initial_counts)
        }
        # Every panel line contributes zero-drug control targets, regardless of legacy membership.
        self.allowed_pair_mask = self.table.identity_training_allowed.to_numpy()
        self.allowed_line_ids = set(
            self.table.loc[self.table.identity_training_allowed, "line_index"]
        )
        assert self.allowed_pair_mask[self.pilot_pairs].all()
        if name == "PRnet":
            self.adapter = Adapter("prnet", self)
            self.model = self.adapter.model
            self.opt = self.adapter.opts[0]
        else:
            from state.tx.models.state_transition import (
                StateTransitionPerturbationModel,
            )

            with contextlib.redirect_stdout(io.StringIO()):
                self.model = StateTransitionPerturbationModel(
                    **json.loads((H / "architecture.json").read_text())
                )
            self.model.relu = torch.nn.Softplus()
            self.opt = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        ck = torch.load(
            P / name / "convergence/pilot.pt", map_location="cpu", weights_only=False
        )
        self.model.load_state_dict(ck["model"])
        self.opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["torch_rng"])
        self.gen.set_state(ck["data_rng"])
        self.rng.bit_generator.state = copy.deepcopy(ck["numpy_rng"])
        self.counts = self.initial_counts.copy()
        self.taken = np.zeros(4136, dtype=int)
        self.rows = {j: v.copy() for j, v in self.base_rows.items()}
        self.events = []
        self.checkpoint_sha = hashlib.sha256(
            (P / name / "convergence/pilot.pt").read_bytes()
        ).hexdigest()
        seed = int(os.environ.get("RESTART_SEED", "0"))
        self.gen.manual_seed(2026112200 + 10 * seed + 2)
        self.rng = np.random.default_rng(2026112200 + 10 * seed + 3)
        self.sel_rng = np.random.default_rng(seed)
        torch.manual_seed(2026112200 + 10 * seed + 1)
        prefix_counts = np.bincount(
            [e["pair_id"] for e in CFG["common_prefix"]],
            weights=[e["cells"] for e in CFG["common_prefix"]],
            minlength=4136,
        ).astype(int)
        self.orders = [
            np.r_[
                a[: prefix_counts[j]],
                a[prefix_counts[j] :][
                    np.random.default_rng(
                        np.random.SeedSequence([20261122, seed, j])
                    ).permutation(max(0, len(a) - prefix_counts[j]))
                ],
            ]
            for j, a in enumerate(self.orders)
        ]
        self.static_cell = self.normalize(self.se.mean(1).numpy()[self.ln[self.ids]])
        self.static_drug = self.normalize(self.chem.numpy()[self.dn[self.ids]])
        self.refresh_labels()

    @staticmethod
    def normalize(x):
        x = np.asarray(x, dtype=np.float64)
        return x / np.sqrt(np.max(np.sum(x * x, axis=1)) + 1e-12)

    def add(self, j, event=None):
        j = int(j)
        off = int(self.taken[j])
        b = int(event["cells"])
        assert j in self.ids and off + b <= self.available[j]
        if event is not None:
            assert event["pool_start"] == off
        srcrows = self.orders[j][off : off + b]
        x = np.asarray(array(self.pools[j]["path"])[srcrows])
        assert len(x) == b and np.isfinite(x).all()
        self.bank[self.n : self.n + b] = torch.from_numpy(x)
        new = np.arange(self.n, self.n + b)
        self.rows[j] = np.r_[self.rows.get(j, np.empty(0, dtype=int)), new]
        if hasattr(self, "bank_labels"):
            self.bank_labels[self.n : self.n + b] = j
        self.n += b
        self.taken[j] += b
        self.counts[j] += b
        self.events.append(event or dict(pair_id=j, pool_start=off, cells=b))
        return new

    def snapshot(self):
        return dict(
            new_batch=self.new_batch.state_dict(),
            model=copy.deepcopy(self.model.state_dict()),
            optimizer=copy.deepcopy(self.opt.state_dict()),
            torch_rng=torch.get_rng_state(),
            data_rng=self.gen.get_state(),
            numpy_rng=copy.deepcopy(self.rng.bit_generator.state),
            selection_rng=copy.deepcopy(self.sel_rng.bit_generator.state),
            events=copy.deepcopy(self.events),
            counts=self.counts.copy(),
            taken=self.taken.copy(),
        )

    def restore(self, s):
        self.new_batch.load_state_dict(s["new_batch"])
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(copy.deepcopy(s["optimizer"]))
        self.n = self.n0
        self.rows = {j: v.copy() for j, v in self.base_rows.items()}
        self.counts = self.initial_counts.copy()
        self.taken = np.zeros(4136, dtype=int)
        self.events = []
        for event in s["events"]:
            self.add(event["pair_id"], copy.deepcopy(event))
        assert np.array_equal(self.counts, s["counts"]) and np.array_equal(
            self.taken, s["taken"]
        )
        torch.set_rng_state(s["torch_rng"])
        self.gen.set_state(s["data_rng"])
        self.rng.bit_generator.state = copy.deepcopy(s["numpy_rng"])
        self.sel_rng.bit_generator.state = copy.deepcopy(s["selection_rng"])

    def reset_new_batch(self, new):
        if self.name == "STATE":
            self.new_batch.reset(new, self.bank_labels[torch.as_tensor(new)])
        else:
            self.new_batch.reset(new)

    def train_step(self, new=None, lr=1e-4):
        assert not self.counts[~self.allowed_pair_mask].any()
        self.control_ids = torch.as_tensor(
            sorted(set(self.ln[self.counts > 0])), dtype=torch.long
        )
        assert set(self.control_ids.tolist()) <= self.allowed_line_ids
        self.model.train()
        if self.name == "PRnet":
            if new is None:
                ix = torch.randint(self.n, (384,), generator=self.gen)
            else:
                assert torch.equal(torch.as_tensor(new), self.new_batch.rows)
                ix = torch.cat(
                    [
                        self.new_batch.draw(128, self.gen),
                        torch.randint(self.n - len(new), (256,), generator=self.gen),
                    ]
                )
            # Recover pair labels without exposing any unacquired cell to training.
            labels = self.bank_labels[ix]
            cl = self.control_ids[
                torch.randint(len(self.control_ids), (128,), generator=self.gen)
            ]
            cr = torch.randint(750, (128,), generator=self.gen)
            batch = dict(
                x=torch.cat([self.bank[ix], self.ctrl[cl, cr]]),
                line=torch.cat([self.li[labels], cl]),
                drug=torch.cat(
                    [self.di[labels], torch.full((128,), 94, dtype=torch.long)]
                ),
            )
            return self.adapter.step(batch, 0, lr / 1e-3)
        # STATE retains eight condition-homogeneous sets of 128 cells.
        cnt = self.counts.copy()
        lines = []
        chemistry = []
        targets = []
        cutoff = self.n
        if new is not None:
            new = torch.as_tensor(new, dtype=torch.long)
            assert torch.equal(new, self.new_batch.rows)
            cutoff = int(new[0])
            assert torch.equal(new, torch.arange(cutoff, self.n))
            cnt -= np.bincount(self.bank_labels[new].numpy(), minlength=len(cnt))
            assert (cnt >= 0).all()
            for _ in range(2):
                j, rr = self.new_batch.draw_set(self.gen)
                assert torch.all(self.bank_labels[rr] == j) and torch.all(rr >= cutoff)
                lines.append(int(self.li[j]))
                chemistry.append(self.chem[self.di[j]])
                targets.append(self.bank[rr])
        candidates = np.flatnonzero(cnt)
        js = self.rng.choice(candidates, 6 - len(lines), p=cnt[candidates] / cnt.sum())
        for j in js:
            available_rows = self.rows[int(j)]
            available_rows = available_rows[available_rows < cutoff]
            assert len(available_rows) == cnt[j]
            rr = self.rng.choice(available_rows, 128, replace=True)
            assert np.all(rr < cutoff) and torch.all(
                self.bank_labels[torch.as_tensor(rr)] == int(j)
            )
            lines.append(int(self.li[j]))
            chemistry.append(self.chem[self.di[j]])
            targets.append(self.bank[torch.as_tensor(rr)])
        # Independent control target/source draws from each sampled line; zero chemistry denotes control.
        control_lines = self.control_ids[
            torch.randint(len(self.control_ids), (2,), generator=self.gen)
        ]
        for li in control_lines:
            target_rows = torch.randint(750, (128,), generator=self.gen)
            lines.append(int(li))
            chemistry.append(torch.zeros_like(self.chem[0]))
            targets.append(self.ctrl[li, target_rows])
        li = torch.tensor(lines)
        cr = torch.randint(750, (8, 128), generator=self.gen)
        batch = dict(
            ctrl_cell_emb=self.se[li[:, None], cr].reshape(-1, 2048),
            pert_emb=torch.stack(chemistry).repeat_interleave(128, 0),
        )
        target = torch.stack(targets)
        assert target.shape == (8, 128, 1977)
        assert torch.count_nonzero(batch["pert_emb"][-256:]) == 0
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred = self.model(batch)
        loss = self.model._compute_distribution_loss(
            pred.float().reshape(8, 128, 1977), target
        ).mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 10, error_if_nonfinite=True
        )
        self.opt.step()
        return float(loss.detach())

    def refresh_labels(self):
        if not hasattr(self, "bank_labels"):
            self.bank_labels = torch.empty(
                self.n0 + CFG["budget_cells"], dtype=torch.long
            )
            self.bank_labels[: self.n0] = torch.from_numpy(self.pilot_pairs)
        offset = self.n0
        for event in self.events:
            self.bank_labels[offset : offset + event["cells"]] = event["pair_id"]
            offset += event["cells"]

    @torch.inference_mode()
    def predict(self, ids):
        self.model.eval()
        ids = np.asarray(ids)
        if self.name == "PRnet":
            out = self.adapter.predict(ids, 128, 16).numpy()
        else:
            out = []
            for start in range(0, len(ids), 8):
                js = ids[start : start + 8]
                b = dict(
                    ctrl_cell_emb=self.se[self.li[js]][:, self.query].reshape(-1, 2048),
                    pert_emb=self.chem[self.di[js]].repeat_interleave(128, 0),
                )
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = self.model(b)
                out.append(y.float().reshape(len(js), 128, 1977).mean(1).numpy())
            out = np.concatenate(out)
        assert np.isfinite(out).all()
        return out

    def initialize_menu(self):
        self.catalog = pd.read_csv(H / "batch_catalog.csv")
        a = pd.read_csv(H / "batch_allocations.csv")
        ix = {b: i for i, b in enumerate(self.catalog.batch_id)}
        self.bundle = np.zeros((len(self.catalog), 4136), dtype=np.int32)
        self.bundle[a.batch_id.map(ix), a.pair_id] = a.cells
        self.cost = self.catalog.total_cells.to_numpy()
        assert np.array_equal(self.bundle.sum(1), self.cost)
        self.used_actions = set()

    def feasible(self):
        good = (self.cost <= CFG["budget_cells"] - (self.n - self.n0)) & np.all(
            self.bundle <= self.available - self.taken, axis=1
        )
        if self.used_actions:
            good[list(self.used_actions)] = False
        return np.flatnonzero(good)

    def acquire_bundle(self, index):
        assert index in self.feasible()
        allocation = self.bundle[index]
        events = []
        for j in np.flatnonzero(allocation):
            e = dict(
                pair_id=int(j),
                pool_start=int(self.taken[j]),
                cells=int(allocation[j]),
                batch_id=self.catalog.batch_id.iloc[index],
            )
            self.add(int(j), e)
            events.append(e)
        self.used_actions.add(index)
        return events


from scipy.sparse import csr_matrix
from selection import posterior_features, badge_pick


class Runtime(BaseRuntime):
    def initialize_menu(self):
        super().initialize_menu()
        self.plan = pd.read_csv(WORK / "fit/ITERATIVE_PLAN.csv")
        ix = {b: i for i, b in enumerate(self.catalog.batch_id)}
        self.actions = self.plan.batch_id.map(ix).to_numpy(dtype=int)
        assert self.plan.total_cells.sum() == 496000
        self.menu_weights = csr_matrix(
            self.bundle[:, self.ids].astype(float) / self.cost[:, None]
        )
        rng = np.random.default_rng(2026112101)
        # Preserve the recorded projection RNG stream, without executing the discarded selector.
        rng.choice([-1.0, 1.0], size=(2048 + 32 + 1977, 128))
        self.badge_projection = rng.choice([-1.0, 1.0], size=(1977, 256)) / 16.0

    def freeze_features(self):
        response = self.predict(self.ids) - self.cm[self.ln[self.ids]]
        features = np.concatenate(
            [self.static_cell, self.static_drug, self.normalize(response)], axis=1
        ) / np.sqrt(3)
        self.fixed_features = torch.from_numpy(features.astype(np.float32))

    def select_bundle(self, method):
        avail = self.feasible()
        assert len(avail), "No feasible bundle at remaining budget"
        if method == "iterative":
            action = int(self.actions[len(self.used_actions)])
            assert action in avail
            return action, float(
                self.plan.predicted_increment.iloc[len(self.used_actions)]
            )
        if method == "random":
            return int(self.sel_rng.choice(avail)), None
        if method == "badge":
            features = self.predict(self.ids).astype(float) @ self.badge_projection
            features /= np.sqrt(np.mean(np.sum(features * features, axis=1)) + 1e-12)
            actions = np.asarray(self.menu_weights @ features)
            seen = features[self.counts[self.ids] > 0]
            transformed = posterior_features(actions, seen, sigma=0.1)
            used = np.array(sorted(self.used_actions), dtype=int)
            choice, score = badge_pick(
                transformed[avail], transformed[used], self.sel_rng
            )
            return int(avail[choice]), score
        if method != "iterpert_fixed":
            raise ValueError(method)
        fresh = self.ids[self.counts[self.ids] == 0]
        value = np.zeros(4136)
        if len(fresh):
            f = self.fixed_features
            where = np.full(4136, -1)
            where[self.ids] = np.arange(len(self.ids))
            seen = self.ids[self.counts[self.ids] > 0]
            b = f[where[seen]]
            bn = (b * b).sum(1)
            for begin in range(0, len(fresh), 128):
                js = fresh[begin : begin + 128]
                x = f[where[js]]
                value[js] = (
                    torch.clamp(
                        (x * x).sum(1)[:, None] + bn[None, :] - 2 * (x @ b.T), min=0
                    )
                    .min(1)
                    .values.numpy()
                )
        scores = (self.bundle[avail] @ value) / self.cost[avail]
        if not np.any(scores > 0):
            scores = (
                -(self.bundle[avail] @ self.counts.astype(float)) / self.cost[avail]
            )
        score = float(scores.max())
        candidates = avail[np.isclose(scores, score, rtol=1e-10, atol=1e-12)]
        return int(self.sel_rng.choice(candidates)), score
