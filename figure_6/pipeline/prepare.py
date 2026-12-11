"""Rebuild the fixed manuscript inputs directly from public Tahoe metadata/counts."""

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
KEYS = ["plate", "sample", "cell_name", "cell_line"]
UID_KEYS = ["plate", "sample", "BARCODE_SUB_LIB_ID", "cell_line"]


def seed(*parts):
    return int.from_bytes(
        hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "little"
    )


def uid_digest(values):
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def normalize(counts, rate, rng):
    counts = rng.binomial(np.asarray(counts, dtype=np.int64), rate)
    return np.log1p(counts / np.maximum(counts.sum(1), 1)[:, None] * 10000).astype(
        np.float32
    )


def metadata(data, lookup):
    """Preserve the original Arrow row order until the explicit UID sort."""
    lookup = lookup.drop_duplicates(KEYS)
    table = ds.dataset(data / "metadata/obs_metadata.parquet").to_table(
        columns=KEYS + ["BARCODE_SUB_LIB_ID", "tscp_count"],
        filter=(ds.field("pass_filter") == "full")
        & ds.field("plate").isin(lookup.plate.unique().tolist())
        & ds.field("sample").isin(lookup["sample"].unique().tolist())
        & ds.field("cell_name").isin(lookup.cell_name.unique().tolist()),
    )
    frame = table.to_pandas()
    for key in KEYS + ["BARCODE_SUB_LIB_ID"]:
        frame[key] = frame[key].astype(str)
    frame = frame.merge(lookup, on=KEYS, validate="many_to_one")
    frame["cell_uid"] = frame[UID_KEYS].agg("|".join, axis=1)
    assert frame.cell_uid.is_unique
    return frame


def plan(data, work):
    out = work / "metadata"
    out.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(CONFIG / "conditions.csv")
    old = pd.read_csv(CONFIG / "legacy_pairs.csv").set_index("pair_id")
    sampled = metadata(data, pd.read_csv(CONFIG / "sampled_groups.csv"))
    sampled = (
        sampled.sort_values("cell_uid")
        .groupby("group_id", group_keys=False)
        .sample(n=1000, random_state=20261025)
        .sort_values(["group_id", "cell_uid"])
        .reset_index(drop=True)
    )
    sampled.to_parquet(out / "sampled.parquet", index=False)
    bank = metadata(data, pd.read_csv(CONFIG / "bank_groups.csv"))
    bank["cell_hash"] = pd.util.hash_pandas_object(
        bank[UID_KEYS], index=False
    ).to_numpy(np.uint64)
    bank_cfg = pd.read_csv(CONFIG / "bank_config.csv").set_index("group_id")
    bank = bank.sort_values(["group_id", "cell_hash"])
    limit = bank.group_id.map(bank_cfg.kind).map({"control": 750, "treated": 1000})
    bank = bank[bank.groupby("group_id").cumcount() < limit]
    protected = {
        int(j): set(g.iloc[750:].cell_uid)
        for j, g in bank.groupby("group_id")
        if bank_cfg.loc[j, "kind"] == "treated"
    }
    raw = (
        metadata(data, q[KEYS + ["pair_id"]])
        .sort_values(["pair_id", "cell_uid"])
        .reset_index(drop=True)
    )
    assert len(raw) == int(q.n_cells.sum())
    expected = json.loads((CONFIG / "expected_uid_sets.json").read_text())
    alt = pd.read_csv(CONFIG / "inherited_evaluation_groups.csv").set_index(
        ["cell_name", "drug"]
    )
    assert alt.index.is_unique
    roles = []
    raw_groups = raw.groupby("pair_id").indices
    for row in q.itertuples():
        g = raw.iloc[raw_groups[row.pair_id]].copy()
        assert len(g) == row.n_cells
        uid = g.cell_uid.to_numpy()
        legacy = int(row.legacy_pair_id) if pd.notna(row.legacy_pair_id) else None
        if legacy is not None and legacy < 400:
            orig = sampled[
                (sampled.plate == "plate6")
                & (sampled.cell_name == row.cell_name)
                & (sampled.drug == row.drug)
            ].sort_values("cell_uid")
            assert len(orig) == 1000
            gid = int(orig.group_id.iloc[0])
            perm = np.random.default_rng(70000 + gid).permutation(1000)
            test = orig.iloc[np.r_[perm[:200], perm[950:]]].cell_uid.to_numpy()
        elif legacy is not None and legacy < 1200:
            h = pd.util.hash_pandas_object(g[UID_KEYS], index=False).to_numpy(np.uint64)
            candidates = pd.DataFrame(
                {
                    "uid": uid,
                    "hash": h,
                    "protected": g.cell_uid.isin(
                        protected[int(old.loc[legacy, "source_group"])]
                    ).to_numpy(),
                }
            )
            test = (
                candidates.sort_values(["protected", "hash"], ascending=[False, True])
                .uid.iloc[:250]
                .to_numpy()
            )
        elif legacy is not None:
            test = uid[
                np.random.default_rng(202611170000 + legacy).choice(
                    len(g), 250, replace=False
                )
            ]
        elif len(g) < 750:
            test = uid[
                np.random.default_rng(
                    np.random.SeedSequence([20261122, row.pair_id, 741])
                ).permutation(len(g))[:250]
            ]
        else:
            perm = np.random.default_rng(
                np.random.SeedSequence([20261120, row.pair_id])
            ).permutation(len(g))
            shuffled = uid[perm]
            inherited = set()
            if (row.cell_name, row.drug) in alt.index:
                k = int(alt.loc[(row.cell_name, row.drug), "alternate_pair_id"])
                inherited = set(
                    uid[
                        np.random.default_rng(202611180000 + k).choice(
                            len(g), 250, replace=False
                        )
                    ]
                )
            test = np.r_[
                [u for u in shuffled if u in inherited],
                [u for u in shuffled if u not in inherited][: 250 - len(inherited)],
            ]
        assert uid_digest(test) == expected["evaluation"][str(row.pair_id)], (
            "evaluation split",
            row.pair_id,
        )
        rest = uid[~np.isin(uid, test)]
        pilot, candidate = [], []
        if legacy is not None and bool(old.loc[legacy, "pilot"]):
            ix = np.random.default_rng(20261117 + legacy).permutation(len(rest))
            pilot = rest[ix[: len(rest) // 2]]
            candidate = rest[ix[len(rest) // 2 :]]
            assert uid_digest(pilot) == expected["pilot"][str(legacy)], (
                "pilot split",
                legacy,
            )
        elif legacy is not None:
            ix = np.random.default_rng(202611020000 + legacy).permutation(len(rest))
            candidate = rest[ix[250 if legacy >= 400 else 0 :]]
        elif len(g) >= 750:
            candidate = np.array([u for u in shuffled if u not in set(test)])[250:]
        g["role"] = "reserve"
        g.loc[g.cell_uid.isin(test), "role"] = "evaluation"
        g.loc[g.cell_uid.isin(pilot), "role"] = "pilot"
        g.loc[g.cell_uid.isin(candidate), "role"] = "candidate"
        if row.eligible:
            assert (g.role == "candidate").sum() == row.candidate_cells
        roles.append(g)
    treated = pd.concat(roles, ignore_index=True)
    treated.to_parquet(out / "treated.parquet", index=False)
    controls, references = [], []
    for row in q.drop_duplicates("line_index").sort_values("line_index").itertuples():
        earlier = sampled[
            (sampled.plate == "plate6")
            & (sampled.kind == "control")
            & (sampled.cell_name == row.cell_name)
        ]
        if len(earlier):
            earlier = earlier.sort_values("cell_uid")
            gid = int(earlier.group_id.iloc[0])
            order = np.random.default_rng(seed("UID_ORDER", gid, 20261026)).permutation(
                1000
            )
            ctrl = earlier.iloc[order].copy()
            ctrl["control_recipe"] = "sampled"
        else:
            group = bank_cfg[
                (bank_cfg.kind == "control") & (bank_cfg.cell_name == row.cell_name)
            ]
            assert len(group) == 1
            gid = int(group.index[0])
            ctrl = bank[bank.group_id == gid].sort_values("cell_hash").copy()
            ctrl["control_recipe"] = "bank"
        assert len(ctrl) in [750, 1000]
        ctrl["line_index"] = row.line_index
        ctrl["control_order"] = np.arange(len(ctrl))
        controls.append(ctrl)
        # Query inputs use the first750; only those are excluded from independent references.
        lookup = pd.read_csv(CONFIG / "bank_groups.csv")
        lookup = lookup[lookup.cell_name == row.cell_name]
        gids = bank_cfg.index[
            (bank_cfg.kind == "control") & (bank_cfg.cell_name == row.cell_name)
        ]
        lookup = lookup[lookup.group_id.isin(gids)]
        population = metadata(data, lookup).sort_values("cell_uid")
        population = population[~population.cell_uid.isin(ctrl.iloc[:750].cell_uid)]
        ix = np.random.default_rng(2026112200 + row.line_index).permutation(
            len(population)
        )[:750]
        ref = population.iloc[ix].sort_values("cell_uid").copy()
        ref["line_index"] = row.line_index
        assert len(ref) >= 2
        references.append(ref)
    control = pd.concat(controls, ignore_index=True)
    reference = pd.concat(references, ignore_index=True)
    control.to_parquet(out / "controls.parquet", index=False)
    reference.to_parquet(out / "reference_controls.parquet", index=False)
    targets = pd.concat(
        [
            treated[UID_KEYS + ["tscp_count"]],
            control[UID_KEYS + ["tscp_count"]],
            reference[UID_KEYS + ["tscp_count"]],
        ],
        ignore_index=True,
    ).drop_duplicates(UID_KEYS)
    targets["cell_uid"] = targets[UID_KEYS].agg("|".join, axis=1)
    targets["row"] = np.arange(len(targets))
    targets["control"] = targets.cell_uid.isin(
        set(control.cell_uid) | set(reference.cell_uid)
    )
    targets.to_parquet(out / "targets.parquet", index=False)
    (out / "READY.json").write_text(
        json.dumps(
            {
                "pilot_split_hashes_match": True,
                "evaluation_split_hashes_match": True,
                "rows": len(targets),
            },
            indent=2,
        )
    )


def extract(data, work):
    """One pass over public shards; save bounded parts, never per-cell files."""
    out = work / "raw"
    out.mkdir(exist_ok=True)
    targets = pd.read_parquet(work / "metadata/targets.parquet").set_index("cell_uid")
    genes = pd.read_csv(CONFIG / "genes.csv").token_id.to_numpy(int)
    vocabulary = pd.read_csv(CONFIG / "encoder_genes.csv").token_id.to_numpy(int)
    size = max(genes.max(), vocabulary.max()) + 1
    lut = np.full(size, -1, np.int32)
    lut[genes] = np.arange(len(genes))
    full_lut = np.full(size, -1, np.int32)
    full_lut[vocabulary] = np.arange(len(vocabulary))
    keys = targets[["row", "control", "tscp_count"]].to_dict("index")
    paths = sorted((data / "data").glob("train-*.parquet"))
    if not paths:
        raise FileNotFoundError("No Tahoe expression shards; run download first")
    for part in range(32):
        receipt = out / f"part_{part:02d}.json"
        if receipt.exists():
            continue
        matrices, rows, full_matrices, full_rows = [], [], [], []
        for path in paths[part::32]:
            scanner = ds.dataset(path).scanner(
                columns=[
                    "plate",
                    "sample",
                    "BARCODE_SUB_LIB_ID",
                    "cell_line_id",
                    "genes",
                    "expressions",
                ],
                filter=ds.field("plate") == "plate6",
                batch_size=4096,
            )
            for batch in scanner.to_batches():
                records = batch.to_pylist()
                rr, cc, vv, ids, fr, fc, fv, fids = [], [], [], [], [], [], [], []
                for record in records:
                    uid = "|".join(
                        [
                            record["plate"],
                            record["sample"],
                            record["BARCODE_SUB_LIB_ID"],
                            record["cell_line_id"],
                        ]
                    )
                    if uid not in keys:
                        continue
                    info = keys[uid]
                    tokens = np.asarray(record["genes"])
                    values = np.asarray(record["expressions"])
                    assert tokens[0] == 1 and values[0] == -2
                    tokens, values = tokens[1:], values[1:]
                    assert (values >= 0).all() and np.array_equal(
                        values, values.astype(np.int64)
                    )
                    assert int(values.sum()) == info["tscp_count"]
                    inside = tokens < size
                    mapped = np.full(len(tokens), -1, np.int32)
                    mapped[inside] = lut[tokens[inside]]
                    keep = (mapped >= 0) & (values > 0)
                    rr.extend([len(ids)] * int(keep.sum()))
                    cc.extend(mapped[keep])
                    vv.extend(values[keep])
                    ids.append(info["row"])
                    if info["control"]:
                        assert inside.all() and (full_lut[tokens] >= 0).all()
                        keep = values > 0
                        fr.extend([len(fids)] * int(keep.sum()))
                        fc.extend(full_lut[tokens[keep]])
                        fv.extend(values[keep])
                        fids.append(info["row"])
                if ids:
                    matrices.append(
                        sparse.csr_matrix(
                            (np.asarray(vv, np.int32), (rr, cc)),
                            shape=(len(ids), len(genes)),
                        )
                    )
                    rows.extend(ids)
                if fids:
                    full_matrices.append(
                        sparse.csr_matrix(
                            (np.asarray(fv, np.int32), (fr, fc)),
                            shape=(len(fids), len(vocabulary)),
                        )
                    )
                    full_rows.extend(fids)
        sparse.save_npz(
            out / f"panel_{part:02d}.npz",
            (
                sparse.vstack(matrices, format="csr")
                if matrices
                else sparse.csr_matrix((0, len(genes)), dtype=np.int32)
            ),
        )
        sparse.save_npz(
            out / f"controls_{part:02d}.npz",
            (
                sparse.vstack(full_matrices, format="csr")
                if full_matrices
                else sparse.csr_matrix((0, len(vocabulary)), dtype=np.int32)
            ),
        )
        np.save(out / f"rows_{part:02d}.npy", np.asarray(rows, dtype=np.int64))
        np.save(
            out / f"control_rows_{part:02d}.npy", np.asarray(full_rows, dtype=np.int64)
        )
        receipt.write_text(
            json.dumps({"cells": len(rows), "control_cells": len(full_rows)})
        )
        print("extracted part", part + 1, "of32", flush=True)


def assemble(work):
    out = work / "data"
    out.mkdir(exist_ok=True)
    (out / "pools").mkdir(exist_ok=True)
    (work / "pilot").mkdir(exist_ok=True)
    m = work / "metadata"
    targets = pd.read_parquet(m / "targets.parquet")
    lookup = targets.set_index("cell_uid").row
    paths = work / "raw"
    rows = np.concatenate([np.load(paths / f"rows_{i:02d}.npy") for i in range(32)])
    assert len(rows) == len(targets) and np.array_equal(
        np.sort(rows), np.arange(len(targets))
    )
    raw = sparse.vstack(
        [sparse.load_npz(paths / f"panel_{i:02d}.npz") for i in range(32)], format="csr"
    )[np.argsort(rows)]

    def counts(uids):
        return raw[lookup.loc[list(uids)].to_numpy()].toarray()

    q = pd.read_csv(CONFIG / "conditions.csv")
    old = pd.read_csv(CONFIG / "legacy_pairs.csv").set_index("pair_id")
    treated = pd.read_parquet(m / "treated.parquet")
    sampled = pd.read_parquet(m / "sampled.parquet")
    treated_groups = treated.groupby("pair_id").indices
    mean = np.empty((len(q), 1977), np.float64)
    var = np.empty_like(mean)
    sizes = np.empty(len(q), int)
    pilot = {}
    pools = []
    for row in q.itertuples():
        g = treated.iloc[treated_groups[row.pair_id]].sort_values("cell_uid")
        legacy = int(row.legacy_pair_id) if pd.notna(row.legacy_pair_id) else None
        base = g[g.role != "evaluation"] if legacy is not None and legacy < 400 else g
        if legacy is not None and legacy < 400:
            orig = sampled[
                (sampled.plate == "plate6")
                & (sampled.cell_name == row.cell_name)
                & (sampled.drug == row.drug)
            ].sort_values("cell_uid")
            rate = min(1.0, 1000 / float(orig.tscp_count.median()))
            ref_all = normalize(
                counts(orig.cell_uid),
                rate,
                np.random.default_rng(20261025 + int(orig.group_id.iloc[0])),
            )
            ref = ref_all[
                orig.cell_uid.isin(g.loc[g.role == "evaluation", "cell_uid"]).to_numpy()
            ]
        else:
            rate = min(1.0, 1000 / float(base.tscp_count.median()))
        norm_seed = (
            202611010000 + legacy if legacy is not None else 202611200000 + row.pair_id
        )
        arr = normalize(counts(base.cell_uid), rate, np.random.default_rng(norm_seed))
        index = pd.Series(np.arange(len(base)), index=base.cell_uid)
        if legacy is None or legacy >= 400:
            ref = arr[index.loc[g.loc[g.role == "evaluation", "cell_uid"]].to_numpy()]
        mean[row.pair_id] = ref.mean(0, dtype=np.float64)
        var[row.pair_id] = ref.var(0, ddof=1, dtype=np.float64)
        sizes[row.pair_id] = len(ref)
        if legacy is not None and bool(old.loc[legacy, "pilot"]):
            universe = base[base.role != "evaluation"].sort_values("cell_uid")
            indices = np.random.default_rng(20261117 + legacy).permutation(
                len(universe)
            )[: len(universe) // 2]
            pilot[legacy] = arr[index.loc[universe.iloc[indices].cell_uid].to_numpy()]
        candidate = (
            g[g.role == "candidate"].sort_values("cell_uid")
            if row.eligible
            else g.iloc[:0]
        )
        values = (
            arr[index.loc[candidate.cell_uid].to_numpy()]
            if len(candidate)
            else np.empty((0, 1977), np.float32)
        )
        np.save(out / "pools" / f"p{row.pair_id:04d}.npy", values)
        order = np.random.default_rng(
            np.random.SeedSequence([20261120, 0, row.pair_id])
        ).permutation(len(candidate))
        np.save(out / "pools" / f"o{row.pair_id:04d}.npy", order)
        pools.append(
            dict(
                pair_id=row.pair_id,
                path=str(out / "pools" / f"p{row.pair_id:04d}.npy"),
                cells=len(candidate),
                order_file=str(out / "pools" / f"o{row.pair_id:04d}.npy"),
            )
        )
    np.savez_compressed(out / "truth_stats.npz", mean=mean, var=var, n=sizes)
    (out / "pools.json").write_text(json.dumps(pools))
    pp = pd.read_csv(CONFIG / "pilot_pairs.csv")
    legacy_ids = sorted(pilot)
    expression = np.concatenate([pilot[j] for j in legacy_ids])
    pair_ids = np.concatenate(
        [np.full(len(pilot[j]), j, dtype=np.int64) for j in legacy_ids]
    )
    assert len(expression) == 153338
    np.save(work / "pilot/pilot_expression.npy", expression)
    np.save(work / "pilot/pilot_pair_ids.npy", pair_ids)
    mapping = (
        q.dropna(subset=["legacy_pair_id"])
        .set_index("legacy_pair_id")
        .pair_id.to_dict()
    )
    np.save(
        out / "pilot_pair_ids.npy",
        np.array([mapping[j] for j in pair_ids], dtype=np.int64),
    )
    for name, values in [
        ("line_index", q.line_index),
        ("drug_index", q.drug_index),
        ("initial_counts", q.pilot_cells),
        ("available", q.candidate_cells),
    ]:
        np.save(out / (name + ".npy"), values.to_numpy())
    controls = pd.read_parquet(m / "controls.parquet")
    refs = pd.read_parquet(m / "reference_controls.parquet")
    bank = pd.read_csv(CONFIG / "bank_config.csv").set_index("group_id")
    control_arrays = []
    refmean = []
    refvar = []
    refn = []
    for li, g in controls.groupby("line_index", sort=True):
        g = g.sort_values("control_order")
        gid = int(g.group_id.iloc[0])
        if g.control_recipe.iloc[0] == "sampled":
            ordered = g.sort_values("cell_uid")
            a = normalize(
                counts(ordered.cell_uid),
                min(1.0, 1000 / float(ordered.tscp_count.median())),
                np.random.default_rng(20261025 + gid),
            )
            order = pd.Series(np.arange(len(ordered)), index=ordered.cell_uid)
            a = a[order.loc[g.cell_uid].to_numpy()]
        else:
            a = np.concatenate(
                [
                    normalize(
                        counts([u]),
                        float(bank.loc[gid, "rho"]),
                        np.random.default_rng(seed("PANEL_UID_THIN", u)),
                    )
                    for u in g.cell_uid
                ]
            )
        control_arrays.append(a[:750])
        ref = refs[refs.line_index == li].sort_values("cell_uid")
        a = normalize(
            counts(ref.cell_uid),
            min(1.0, 1000 / float(ref.tscp_count.median())),
            np.random.default_rng(202611200000 + 4136 + int(li)),
        )
        refmean.append(a.mean(0, dtype=np.float64))
        refvar.append(a.var(0, ddof=1, dtype=np.float64))
        refn.append(len(a))
    ctrl = np.stack(control_arrays)
    np.save(out / "query_controls_expression.npy", ctrl)
    masked = ctrl.copy()
    masked[q.loc[q.heldout_line, "line_index"].unique()] = 0
    np.save(out / "controls_expression.npy", masked)
    np.savez_compressed(
        out / "reference_control_stats.npz",
        mean=np.stack(refmean),
        var=np.stack(refvar),
        n=np.array(refn),
    )
    original_lines = (
        pp.drop_duplicates("line_index").sort_values("line_index").cell_name
    )
    line_map = q.drop_duplicates("cell_name").set_index("cell_name").line_index
    np.save(
        work / "pilot/controls_expression.npy",
        ctrl[line_map.loc[original_lines].to_numpy()],
    )
    for name, values in [("line_index", pp.line_index), ("drug_index", pp.drug_index)]:
        np.save(work / "pilot" / (name + ".npy"), values.to_numpy())
    # Chemical transform is a frozen fitted result; raw structures come from public metadata.
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    dm = pd.read_parquet(
        Path((work / "TAHOE_PATH.txt").read_text()) / "metadata/drug_metadata.parquet"
    )
    smiles = {
        str(r.drug).strip().casefold(): r.canonical_smiles for r in dm.itertuples()
    }
    basis = np.loadtxt(CONFIG / "chemical_basis.csv", delimiter=",")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def chemical(names):
        vectors = []
        for name in names:
            fp = np.zeros(2048)
            DataStructs.ConvertToNumpyArray(
                gen.GetFingerprint(Chem.MolFromSmiles(smiles[name.strip().casefold()])),
                fp,
            )
            z = fp @ basis.T
            vectors.append((z / np.linalg.norm(z)).astype(np.float32))
        return np.stack(vectors)

    np.save(
        out / "chemical.npy",
        chemical(q.drop_duplicates("drug_index").sort_values("drug_index").drug),
    )
    np.save(
        work / "pilot/chemical.npy",
        chemical(pp.drop_duplicates("drug_index").sort_values("drug_index").drug),
    )
    cr = np.concatenate(
        [np.load(paths / f"control_rows_{i:02d}.npy") for i in range(32)]
    )
    full = sparse.vstack(
        [sparse.load_npz(paths / f"controls_{i:02d}.npz") for i in range(32)],
        format="csr",
    )
    where = pd.Series(np.arange(len(cr)), index=cr)
    for li, g in controls.groupby("line_index", sort=True):
        g = g.sort_values("control_order")
        sparse.save_npz(
            out / f"raw_controls_{li:02d}.npz",
            full[where.loc[lookup.loc[g.cell_uid]].to_numpy()],
        )
    (out / "ARRAYS_READY.json").write_text(
        json.dumps(
            {
                "pilot_cells": 153338,
                "pairs": 4136,
                "genes": 1977,
                "eligible_pairs": int(q.eligible.sum()),
                "encoded_controls_ready": False,
            },
            indent=2,
        )
    )


def run(data, work, phase="all"):
    data, work = Path(data).resolve(), Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "TAHOE_PATH.txt").write_text(str(data))
    for name, fn in [
        ("metadata", lambda: plan(data, work)),
        ("extract", lambda: extract(data, work)),
        ("arrays", lambda: assemble(work)),
    ]:
        if phase in ["all", name]:
            fn()
