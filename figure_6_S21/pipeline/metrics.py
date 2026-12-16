from pathlib import Path
import os, json
import numpy as np, torch
from scipy.stats import t as student_t
from runtime import H, R


def reference():
    z = np.load(R / "truth_stats.npz")
    c = np.load(R / "reference_control_stats.npz")
    import pandas as pd

    q = pd.read_csv(H / "conditions.csv")
    li = q.line_index.to_numpy()
    delta = z["mean"] - c["mean"][li]
    a = z["var"] / z["n"][:, None]
    b = c["var"][li] / c["n"][li, None]
    se = a + b
    df = se**2 / np.maximum(
        a * a / (z["n"][:, None] - 1) + b * b / (c["n"][li, None] - 1), 1e-30
    )
    tt = np.divide(delta, np.sqrt(se), out=np.zeros_like(delta), where=se > 0)
    pv = 2 * student_t.sf(abs(tt), df)
    pv = np.where((se == 0) & (delta != 0), 0, pv)
    pv = np.where((se == 0) & (delta == 0), 1, pv)
    order = np.argsort(pv, axis=1)
    sortedp = np.take_along_axis(pv, order, axis=1)
    adj = np.minimum.accumulate(
        (sortedp * 1977 / np.arange(1, 1978))[..., ::-1], axis=1
    )[..., ::-1]
    qq = np.empty_like(pv)
    np.put_along_axis(qq, order, np.minimum(adj, 1), axis=1)
    np.savez_compressed(
        R / "metric_reference.npz",
        mean=z["mean"],
        var=z["var"],
        n=z["n"],
        control_mean=c["mean"],
        delta=delta,
        q=qq,
        sig=qq < 0.05,
    )
    (H / "METRIC_REFERENCE_READY.json").write_text(
        json.dumps(
            {
                "passed": True,
                "test": "Welch, two-sided, BH within pair over1977genes",
                "precision": "predicted absolute effect top50, reference q<.05 and matching direction",
                "pairs": 4136,
            }
        )
    )


class Evaluator:
    def __init__(self, rt):
        z = np.load(R / "metric_reference.npz")
        self.mean = z["mean"]
        self.delta = z["delta"]
        self.sig = z["sig"]
        self.ref_n = z["n"]
        self.cm = z["control_mean"]
        self.ids = np.arange(4136)
        self.li = rt.ln
        self.ctrl = torch.from_numpy(np.load(R / "query_controls_expression.npy"))
        self.se = torch.from_numpy(np.load(R / "query_controls_SE.npy"))
        self.center = self.delta - self.delta.mean(1, keepdims=True)
        self.norm = np.linalg.norm(self.center, axis=1)
        self.truth_top = np.argsort(-abs(self.delta), axis=1, kind="stable")[:, :50]
        self.top_mask = np.zeros_like(self.sig)
        np.put_along_axis(self.top_mask, self.truth_top, True, axis=1)

    @torch.inference_mode()
    def predict(self, rt, cell_path=None):
        rt.model.eval()
        mean = np.empty((4136, 1977), np.float32)
        variance = np.empty_like(mean) if rt.name == "PRnet" else None
        out = None
        if cell_path is not None:
            cell_path.parent.mkdir(parents=True, exist_ok=True)
            out = np.lib.format.open_memmap(
                str(cell_path) + ".tmp",
                mode="w+",
                dtype="float32",
                shape=(4136, 128, 1977),
            )
        for start in range(0, 4136, 8):
            js = self.ids[start : start + 8]
            n = len(js)
            li = rt.li[js]
            if rt.name == "PRnet":
                control = self.ctrl[li][:, rt.query].reshape(-1, 1977)
                chem = rt.chem[rt.di[js]][:, None].expand(n, 128, 32).reshape(-1, 32)
                noise = rt.adapter.query_noise[js].reshape(-1, 10)
                raw = rt.model(control, chem, noise)
                y = raw[:, :1977].reshape(n, 128, 1977)
                variance[js] = (
                    torch.nn.functional.softplus(raw[:, 1977:])
                    .reshape(n, 128, 1977)
                    .mean(1)
                    .numpy()
                )
            else:
                batch = {
                    "ctrl_cell_emb": self.se[li][:, rt.query].reshape(-1, 2048),
                    "pert_emb": rt.chem[rt.di[js]].repeat_interleave(128, 0),
                }
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    raw = rt.model(batch)
                y = raw.float().reshape(n, 128, 1977)
            a = y.numpy()
            assert np.isfinite(a).all()
            mean[js] = a.mean(1)
            if out is not None:
                out[js] = a
        if out is not None:
            out.flush()
            del out
            os.replace(str(cell_path) + ".tmp", cell_path)
        return mean, variance

    def compute(self, rt, out, budget, cell_path=None, save_predictions=False):
        pred, var = self.predict(rt, cell_path)
        response = pred - self.cm[self.li]
        center = response - response.mean(1, keepdims=True)
        den = np.linalg.norm(center, axis=1) * self.norm
        rho = np.divide(
            (center * self.center).sum(1),
            den,
            out=np.full(4136, np.nan),
            where=den > 1e-15,
        )
        info = -0.5 * np.log1p(-np.clip(rho, 0, 1 - 1e-12) ** 2)
        mse = ((pred - self.mean) ** 2).mean(1)
        top = np.argsort(-abs(response), axis=1, kind="stable")[:, :50]
        hit = self.sig & (np.sign(response) == np.sign(self.delta))
        precision = np.take_along_axis(hit, top, axis=1).mean(1)
        overlap = np.take_along_axis(self.top_mask, top, axis=1).mean(1)
        counts = rt.counts
        line_seen_treated = np.bincount(rt.ln, weights=counts, minlength=44) > 0
        line_seen = line_seen_treated.copy()
        if rt.name == "PRnet":
            split = json.loads((H / "SPLIT_MANIFEST.json").read_text())
            line_seen[
                rt.table.loc[
                    rt.table.cell_name.isin(split["pilot_PRnet_control_lines"]),
                    "line_index",
                ].unique()
            ] = True
        drug_seen = np.bincount(rt.dn, weights=counts, minlength=94) > 0
        groups = {
            "all": np.ones(4136, bool),
            "seen_seen": line_seen[rt.ln] & drug_seen[rt.dn],
            "unseen_line": ~line_seen[rt.ln] & drug_seen[rt.dn],
            "unseen_drug": line_seen[rt.ln] & ~drug_seen[rt.dn],
            "unseen_both": ~line_seen[rt.ln] & ~drug_seen[rt.dn],
        }
        records = []
        for g, mask in groups.items():
            if mask.any():
                records.append(
                    {
                        "added_cells": budget,
                        "group": g,
                        "pairs": int(mask.sum()),
                        "valid_information_pairs": int(np.isfinite(info[mask]).sum()),
                        "information_nats": float(np.nanmean(info[mask])),
                        "rmse": float(np.sqrt(mse[mask].mean())),
                        "signed_pearson": float(np.nanmean(rho[mask])),
                        "deg_precision50": float(precision[mask].mean()),
                        "top50_overlap": float(overlap[mask].mean()),
                    }
                )
        p = out / f"means_{budget:06d}.npz"
        if save_predictions:
            np.savez_compressed(
                p,
                pair_id=self.ids,
                prediction=pred,
                predictive_variance_mean=np.array([]) if var is None else var,
                rho=rho,
                information=info,
                mse=mse,
                deg_precision50=precision,
                top50_overlap=overlap,
                reference_n=self.ref_n,
                treated_pair_counts=counts,
                seen_lines=line_seen,
                seen_treated_lines=line_seen_treated,
                seen_treated_drugs=drug_seen,
            )
        return records, p
