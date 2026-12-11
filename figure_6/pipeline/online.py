"""Final shared-4k protocol; bounded checkpoint storage and no scheduler calls."""

from pathlib import Path
import json, hashlib, fcntl
import numpy as np
import pandas as pd
import torch


def run(work, model, method, seed=0, save_cells=False, device="cpu"):
    from runtime import Runtime, CFG, H, atomic_save
    from metrics import Evaluator, reference

    torch.set_num_threads(16)
    torch.set_num_interop_threads(1)
    work = Path(work)
    out = work / "runs" / f"seed_{seed}" / (model + "_" + method)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "COMPLETE.json").exists():
        print("Already complete:", out)
        return
    reference()
    rt = Runtime(model, "identity-heldout")
    if device == "cuda":
        from gpu_adapter import enable

        enable(rt)
    rt.initialize_menu()
    ev = Evaluator(rt)
    updates = 0
    curves = []
    training = []
    batches = []
    design = hashlib.sha256((work / "fit/ITERATIVE_PLAN.csv").read_bytes()).hexdigest()

    def snapshot():
        return dict(
            state=rt.snapshot(),
            used_actions=sorted(rt.used_actions),
            fixed_features=rt.fixed_features,
            updates=updates,
            curves=curves,
            training=training,
            batches=batches,
            model=model,
            method=method,
            seed=seed,
            plan_sha256=design,
            device=device,
        )

    def evaluate(budget, keep=False):
        path = (
            out / "final_per_cell_predictions.npy"
            if save_cells and budget == 500000
            else None
        )
        records, _ = ev.compute(rt, out, budget, path, save_predictions=keep)
        curves.extend(records)

    latest = out / "latest.pt"
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        assert (
            checkpoint["device"] == device
            and checkpoint["plan_sha256"] == design
            and checkpoint["seed"] == seed
            and checkpoint["method"] == method
        )
        rt.restore(checkpoint["state"])
        rt.used_actions = set(checkpoint["used_actions"])
        rt.fixed_features = checkpoint["fixed_features"]
        updates = checkpoint["updates"]
        curves = checkpoint["curves"]
        training = checkpoint["training"]
        batches = checkpoint["batches"]
    else:
        evaluate(0, True)
        torch.manual_seed(2026112201)
        rt.gen.manual_seed(2026112202)
        rt.rng = np.random.default_rng(2026112203)
        for i, event in enumerate(CFG["common_prefix"]):
            j = event["pair_id"]
            start = rt.n
            rt.add(
                j,
                dict(
                    pair_id=j,
                    pool_start=int(rt.taken[j]),
                    cells=event["cells"],
                    batch_id=f"common_prefix_{i}",
                ),
            )
            new = np.arange(start, rt.n)
            rt.reset_new_batch(new)
            for _ in range(event["cells"] * 80 // 1000):
                rt.train_step(new)
                updates += 1
        assert rt.n - rt.n0 == 4000 and updates == 320
        rt.freeze_features()
        torch.manual_seed(2026112200 + 10 * seed + 1)
        rt.gen.manual_seed(2026112200 + 10 * seed + 2)
        rt.rng = np.random.default_rng(2026112200 + 10 * seed + 3)
        rt.sel_rng = np.random.default_rng(seed)
        evaluate(4000)
        atomic_save(latest, snapshot())
    milestones = [100000, 200000, 300000, 400000, 500000]
    while rt.n - rt.n0 < 500000:
        before = rt.n - rt.n0
        action, score = rt.select_bundle(method)
        cost = int(rt.cost[action])
        start = rt.n
        crossing = [v for v in milestones if before < v <= before + cost]
        if crossing and before + cost != crossing[0]:
            evaluate(before, True)
        rt.acquire_bundle(action)
        new = np.arange(start, rt.n)
        rt.reset_new_batch(new)
        losses = []
        for _ in range(cost * 80 // 1000):
            value = rt.train_step(new)
            assert np.isfinite(value)
            losses.append(value)
            updates += 1
        assert rt.new_batch.exposure.min() >= 10
        budget = rt.n - rt.n0
        training.append(
            dict(added_cells=budget, updates=updates, loss=float(np.mean(losses)))
        )
        batches.append(
            dict(
                batch_id=rt.catalog.batch_id.iloc[action],
                added_cells=budget,
                cost=cost,
                score=score,
            )
        )
        evaluate(budget, bool(crossing))
        atomic_save(latest, snapshot())
        for name, rows in [
            ("curves", curves),
            ("training", training),
            ("batches", batches),
            ("acquisitions", rt.events),
        ]:
            frame = pd.DataFrame(rows)
            if name == "curves":
                frame = frame.drop_duplicates(["added_cells", "group"], keep="last")
            frame.to_csv(out / (name + ".csv"), index=False)
        print(
            model,
            method,
            seed,
            "cells",
            budget,
            "updates",
            updates,
            "loss",
            training[-1]["loss"],
            flush=True,
        )
    assert (
        updates == 40000
        and rt.taken.sum() == 500000
        and np.all(rt.taken <= rt.available)
    )
    assert not rt.counts[~rt.allowed_pair_mask].any()
    atomic_save(
        out / "model.pt",
        dict(
            model=rt.model.state_dict(),
            model_name=model,
            architecture=json.loads((H / "architecture.json").read_text()),
            genes="config/genes.csv",
            shared_prefix_cells=4000,
            policy_cells=496000,
            seed=seed,
            method=method,
        ),
    )
    (out / "COMPLETE.json").write_text(
        json.dumps(
            {
                "model": model,
                "method": method,
                "seed": seed,
                "updates": updates,
                "added_cells": 500000,
                "per_cell_predictions_saved": save_cells,
                "final_model_sha256": hashlib.sha256(
                    (out / "model.pt").read_bytes()
                ).hexdigest(),
                "bitwise_historical_equivalence_claimed": False,
            },
            indent=2,
        )
        + "\n"
    )
