"""Final recorded pilot schedule, without exploratory timing or stopping searches."""


def run(work, name):
    from pathlib import Path
    import os, sys, json, time, copy, fcntl, hashlib
    import numpy as np, torch, pandas as pd

    H = Path(__file__).resolve().parents[1] / "config"
    cfg = json.loads((H / "protocol.json").read_text())
    cfg["seed"] = cfg["data_seed"]
    R = Path(work) / "pilot"
    O = R / name / "convergence"
    O.mkdir(parents=True, exist_ok=True)
    lock = (O / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert (Path(work) / "data/ENCODER_READY.json").exists()
    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    def save(p, x):
        q = p.with_suffix(".tmp")
        q.write_text(json.dumps(x, indent=2))
        os.replace(q, p)

    def ckpt(p, x):
        q = p.with_suffix(".tmp")
        torch.save(x, q)
        os.replace(q, p)

    class Data:
        def __init__(self):
            self.x = torch.from_numpy(np.load(R / "pilot_expression.npy"))
            self.pairs = torch.from_numpy(np.load(R / "pilot_pair_ids.npy"))
            self.li = torch.from_numpy(np.load(R / "line_index.npy"))
            self.di = torch.from_numpy(np.load(R / "drug_index.npy"))
            self.ctrl = torch.from_numpy(np.load(R / "controls_expression.npy"))
            self.chem = torch.from_numpy(np.load(R / "chemical.npy"))
            self.se = torch.from_numpy(np.load(R / "controls_SE.npy"))
            self.seed = 0
            self.model_seed = cfg["seed"]
            self.gen = torch.Generator().manual_seed(cfg["seed"] + 1)
            self.query = np.random.default_rng(20261027).choice(750, 128, False)

    d = Data()
    ids = np.unique(d.pairs.numpy())
    pair_rows = {int(j): np.flatnonzero(d.pairs.numpy() == j) for j in ids}
    if name == "PRnet":
        from models import Adapter

        a = Adapter("prnet", d)
        model = a.model
        opt = a.opts[0]
    else:
        from state.tx.models.state_transition import StateTransitionPerturbationModel

        model = StateTransitionPerturbationModel(
            **json.loads((H / "architecture.json").read_text())
        )
        model.relu = torch.nn.Softplus()
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    def snapshot(**kw):
        return dict(
            model=copy.deepcopy(model.state_dict()),
            optimizer=copy.deepcopy(opt.state_dict()),
            torch_rng=torch.get_rng_state(),
            data_rng=d.gen.get_state(),
            numpy_rng=copy.deepcopy(rng.bit_generator.state),
            **kw
        )

    def restore(s):
        model.load_state_dict(s["model"])
        opt.load_state_dict(copy.deepcopy(s["optimizer"]))
        torch.set_rng_state(s["torch_rng"])
        d.gen.set_state(s["data_rng"])
        rng.bit_generator.state = copy.deepcopy(s["numpy_rng"])

    def step(item, epoch):
        model.train()
        if name == "PRnet":
            ix = torch.as_tensor(item)
            p = d.pairs[ix]
            cl = torch.randint(20, (128,), generator=d.gen)
            cr = torch.randint(750, (128,), generator=d.gen)
            b = dict(
                x=torch.cat([d.x[ix], d.ctrl[cl, cr]]),
                line=torch.cat([d.li[p], cl]),
                drug=torch.cat([d.di[p], torch.full((128,), 60, dtype=torch.long)]),
            )
            return a.step(b, 0, 1.0 if epoch <= 10 else 0.1)
        js = np.array([j for j, rr in item])
        ix = np.stack([rr for j, rr in item])
        li = d.li[js]
        di = d.di[js]
        cr = torch.randint(750, (len(item), 128), generator=d.gen)
        b = dict(
            ctrl_cell_emb=d.se[li[:, None], cr].reshape(-1, 2048),
            pert_emb=d.chem[di].repeat_interleave(128, 0),
        )
        target = d.x[torch.from_numpy(ix)]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred = model(b)
        loss = model._compute_distribution_loss(
            pred.float().reshape(len(item), 128, 1977), target
        ).mean()
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        return float(loss.detach())

    def plan():
        if name == "PRnet":
            order = rng.permutation(len(d.x))
            return [order[k : k + 384] for k in range(0, len(order), 384)]
        blocks = []
        for j, rr in pair_rows.items():
            order = rng.permutation(rr)
            for k in range(0, len(order), 128):
                chunk = order[k : k + 128]
                if len(chunk) < 128:
                    chunk = np.r_[chunk, rng.choice(rr, 128 - len(chunk), replace=True)]
                blocks.append((j, chunk))
        order = rng.permutation(len(blocks))
        blocks = [blocks[k] for k in order]
        return [blocks[k : k + 8] for k in range(0, len(blocks), 8)]

    @torch.inference_mode()
    def probe():
        model.eval()
        pred = []
        if name == "PRnet":
            pred = a.predict(ids).numpy()
        else:
            for k in range(0, len(ids), 8):
                js = ids[k : k + 8]
                li = d.li[js]
                di = d.di[js]
                b = dict(
                    ctrl_cell_emb=d.se[li][:, d.query].reshape(-1, 2048),
                    pert_emb=d.chem[di].repeat_interleave(128, 0),
                )
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    y = model(b)
                pred.append(y.float().reshape(len(js), 128, 1977).mean(1).numpy())
            pred = np.concatenate(pred)
        truth = np.stack([d.x[rr].mean(0).numpy() for rr in pair_rows.values()])
        assert np.isfinite(pred).all()
        return float(np.sqrt(np.mean((pred - truth) ** 2)))

    if (O / "pilot.pt").exists():
        print("Pilot checkpoint already exists:", O / "pilot.pt")
        return
    updates = 0
    history = []
    start_epoch = 1
    if (O / "latest.pt").exists():
        checkpoint = torch.load(O / "latest.pt", map_location="cpu", weights_only=False)
        restore(checkpoint)
        updates = checkpoint["updates"]
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"] + 1
    for epoch in range(start_epoch, cfg["pilot_epochs"][name] + 1):
        losses = []
        for batch in plan():
            value = step(batch, epoch)
            assert np.isfinite(value)
            losses.append(value)
            updates += 1
        history.append(
            dict(
                epoch=epoch,
                updates=updates,
                loss=float(np.mean(losses)),
                training_rmse=probe(),
            )
        )
        pd.DataFrame(history).to_csv(O / "training.csv", index=False)
        ckpt(O / "latest.pt", snapshot(epoch=epoch, updates=updates, history=history))
        print(name, "epoch", epoch, "loss", history[-1]["loss"], flush=True)
    ckpt(
        O / "pilot.pt",
        snapshot(
            epochs=cfg["pilot_epochs"][name],
            updates=updates,
            history=history,
            training_cells=len(d.x),
            model_name=name,
        ),
    )
    save(
        O / "REBUILD.json",
        dict(
            model=name,
            epochs=cfg["pilot_epochs"][name],
            updates=updates,
            recorded_stopping_epoch=True,
            bitwise_historical_equivalence_claimed=False,
        ),
    )
