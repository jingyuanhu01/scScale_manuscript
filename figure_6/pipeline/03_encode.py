"""Frozen SE-600M control encoding; public assets, fixed per-UID sampling."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from omegaconf import OmegaConf
from safetensors.torch import load_file
from importlib import import_module

seed = import_module("02_prepare").seed

ROOT = Path(__file__).resolve().parents[1]


def run(work, assets, device="cpu"):
    from state.emb.nn.model import StateEmbeddingModel
    from state.emb.data import VCIDatasetSentenceCollator

    work, assets = Path(work), Path(assets)
    cfg = OmegaConf.load(assets / "config.yaml")
    cfg.model.dropout = 0
    cfg.model.batch_size = 8
    cfg.embeddings[cfg.embeddings.current].all_embeddings = str(
        assets / "protein_embeddings.pt"
    )
    pe = torch.load(
        assets / "protein_embeddings.pt", map_location="cpu", weights_only=False
    )
    model = StateEmbeddingModel(
        token_dim=5120,
        d_model=cfg.model.emsize,
        nhead=cfg.model.nhead,
        d_hid=cfg.model.d_hid,
        nlayers=cfg.model.nlayers,
        output_dim=cfg.model.output_dim,
        dropout=0,
        cfg=cfg,
        compiled=False,
    )
    model.pe_embedding = torch.nn.Embedding.from_pretrained(
        torch.stack(list(pe.values())), freeze=True
    )
    weights = load_file(str(assets / "model.safetensors"), device="cpu")
    for suffix in ["0.weight", "0.bias", "1.weight", "1.bias"]:
        a, b = "encoder." + suffix, "gene_embedding_layer." + suffix
        if a in weights and b not in weights:
            weights[b] = weights[a]
        if b in weights and a not in weights:
            weights[a] = weights[b]
    model.load_state_dict(weights, strict=True)
    del weights
    model = model.to(device).eval()
    model.requires_grad_(False)
    genes = pd.read_csv(ROOT / "config/encoder_genes.csv")
    positions = {g: i for i, g in enumerate(pe)}
    mapping = np.array([positions.get(g, -1) for g in genes.gene_symbol.fillna("")])
    valid = mapping >= 0
    assert valid.sum() > 15000
    collator = VCIDatasetSentenceCollator(
        cfg,
        valid_gene_mask={"control": valid},
        ds_emb_mapping_inference={"control": mapping},
        is_train=False,
        precision=torch.bfloat16,
    )
    controls = pd.read_parquet(work / "metadata/controls.parquet")
    encoded = []
    for li, g in controls.groupby("line_index", sort=True):
        path = work / "data" / f"encoded_controls_{li:02d}.npy"
        if path.exists():
            a = np.load(path)
        else:
            raw = sparse.load_npz(work / "data" / f"raw_controls_{li:02d}.npz")
            uids = g.sort_values("control_order").cell_uid.tolist()
            result = []
            for start in range(0, len(uids), 8):
                batches = []
                for j in range(start, min(start + 8, len(uids))):
                    torch.manual_seed(seed("SE_NATIVE_UID", uids[j]) % (2**63 - 1))
                    np.random.seed(seed("SE_NUMPY_UID", uids[j]) % (2**32 - 1))
                    batches.append(
                        collator(
                            [
                                (
                                    torch.log1p(
                                        torch.tensor(
                                            raw[j].toarray(), dtype=torch.float32
                                        )
                                    ),
                                    j,
                                    "control",
                                    0,
                                )
                            ]
                        )
                    )
                batch = []
                for k in range(len(batches[0])):
                    vals = [b[k] for b in batches]
                    batch.append(
                        torch.cat(vals).to(device)
                        if torch.is_tensor(vals[0])
                        else vals[0]
                    )
                with torch.inference_mode(), torch.autocast(
                    device, dtype=torch.bfloat16
                ):
                    _, _, _, embedding, _ = model._compute_embedding_for_batch(
                        tuple(batch)
                    )
                result.append(embedding.float().cpu().numpy())
            a = np.concatenate(result)
            np.save(path, a)
        assert a.shape == (len(g), 2048) and np.isfinite(a).all()
        encoded.append(a[:750])
    a = np.stack(encoded)
    q = pd.read_csv(ROOT / "config/conditions.csv")
    np.save(work / "data/query_controls_SE.npy", a)
    masked = a.copy()
    masked[q.loc[q.heldout_line, "line_index"].unique()] = 0
    np.save(work / "data/controls_SE.npy", masked)
    pp = pd.read_csv(ROOT / "config/pilot_pairs.csv")
    lines = pp.drop_duplicates("line_index").sort_values("line_index").cell_name
    mapping = q.drop_duplicates("cell_name").set_index("cell_name").line_index
    np.save(work / "pilot/controls_SE.npy", a[mapping.loc[lines].to_numpy()])
    (work / "data/ENCODER_READY.json").write_text(
        json.dumps(
            {
                "lines": len(a),
                "cells_per_line": 750,
                "dimensions": 2048,
                "device": device,
                "bitwise_historical_equivalence_claimed": False,
            },
            indent=2,
        )
        + "\n"
    )
