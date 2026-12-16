#!/usr/bin/env python
"""Train scVI from scratch on scTab or embed the fixed DOGMA cell bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
import gpu_memory


LAB_ROOT = Path("@ROOT@")
ROOT = Path("@ROOT@/storage/pretraining_rescue_20261211")
PANEL_FILE = ROOT / "manifests/pca/sctab_hvg_2000.tsv"
CHECKPOINT_ROOT = ROOT / "outputs/cell_extension_12800k/scvi_checkpoints"
OUTPUT_ROOT = ROOT / "outputs/cell_extension_12800k/dogma_scvi_representations"
DOGMA_FILE = LAB_ROOT / "work/dogma_seq/pca_scaling_pipeline/outputs/01_umi_matrices/01_umi_rho100_rep01.h5ad"
COMMON_CELLS_FILE = LAB_ROOT / "work/dogma_seq/pca_scaling_pipeline/outputs/03_umi_scaling/03_common_cells.txt"
SIZES = (2_220, 4_440, 8_880, 17_760, 35_520, 71_040, 142_080, 222_000)
CONFIG = {
    "model_seed": 20260821,
    "epochs": 10,
    "batch_size": 256,
    "n_hidden": 128,
    "n_latent": 128,
    "n_layers": 2,
    "dropout_rate": 0.1,
    "gene_likelihood": "nb",
    "dispersion": "gene",
    "latent_distribution": "normal",
    "objective": "scVI negative-binomial variational objective",
}


def resolve(index: int) -> tuple[int, int]:
    if not 0 <= index < 42:
        raise ValueError("index must be in [0,41]")
    if index < 24:
        return index // 8, SIZES[index % 8]
    if index < 30:
        return (index - 24) // 2, (444000,888000)[(index - 24) % 2]
    if index < 33:
        return index - 30, 1600000
    if index < 36:
        return index - 33, 3200000
    if index < 39:
        return index - 36, 6400000
    return index - 39, 12800000




def genes() -> list[str]:
    values = pd.read_csv(PANEL_FILE, sep="\t")["feature_id"].astype(str).tolist()
    if len(values) != 2_000 or len(set(values)) != 2_000:
        raise ValueError("Invalid fixed scTab panel")
    return values


def set_seed(seed: int | None = None) -> None:
    seed = CONFIG["model_seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def dogma_panel(panel: list[str]) -> tuple[ad.AnnData, pd.Index, int]:
    source = ad.read_h5ad(DOGMA_FILE)
    cells = pd.Index(COMMON_CELLS_FILE.read_text().splitlines(), dtype=str)
    positions = source.obs_names.get_indexer(cells)
    if len(cells) != 21_524 or np.any(positions < 0) or not sp.issparse(source.X):
        raise ValueError("Invalid fixed DOGMA cell bank")
    counts = sp.csr_matrix(source.X[positions], dtype=np.float32)
    source_genes = source.var["ensembl_id"].astype(str).to_numpy()
    lookup = {gene: index for index, gene in enumerate(panel)}
    rows, columns = [], []
    for row, gene in enumerate(source_genes):
        if gene in lookup:
            rows.append(row)
            columns.append(lookup[gene])
    mapping = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(source.n_vars, len(panel)))
    matrix = sp.csr_matrix(counts @ mapping, dtype=np.float32)
    matrix.eliminate_zeros()
    return ad.AnnData(matrix, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=panel)), cells, len(set(source_genes).intersection(panel))


def train(index: int, overwrite: bool) -> None:
    import scvi

    seed, n_cells = resolve(index)
    seed = int(os.environ.get("TRAINING_SEED", seed))
    n_cells = int(os.environ.get("TRAINING_N_CELLS", n_cells))
    model_id = os.environ.get("PRETRAINING_UMI_MODEL_ID", f"sctab_seed{seed}_n{n_cells}_scvi")
    checkpoint_root = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", CHECKPOINT_ROOT))
    destination = checkpoint_root / model_id
    if (destination / "_SUCCESS").exists() and not overwrite:
        print(f"Reusing complete checkpoint {model_id}", flush=True)
        return
    destination.mkdir(parents=True, exist_ok=True)
    set_seed(CONFIG["model_seed"])
    scvi.settings.seed = CONFIG["model_seed"]
    panel = genes()
    source_file = Path(os.environ.get(
        "PRETRAINING_UMI_INPUT",
        ROOT / f"data/nested_raw/seed_{seed}/sctab_seed{seed}_n{n_cells}_raw.h5ad",
    ))
    source = ad.read_h5ad(source_file)
    if source.n_obs != n_cells or source.n_vars not in (2_000, 19_331):
        raise ValueError(f"Unexpected scVI source matrix: {source.shape}")
    matrix = sp.csr_matrix(source.X if source.n_vars == 2_000 else source[:, panel].X, dtype=np.float32)
    matrix.eliminate_zeros()
    keep = np.diff(matrix.indptr) > 0
    train_data = ad.AnnData(matrix[keep], var=pd.DataFrame(index=panel))
    scvi.model.SCVI.setup_anndata(train_data)
    initial_checkpoint = os.environ.get("INITIAL_CHECKPOINT")
    if initial_checkpoint:
        model = scvi.model.SCVI.load(initial_checkpoint, adata=train_data, accelerator=os.environ.get("TRAIN_DEVICE","cuda").replace("cuda","gpu"), device=1)
        print(f"Initialized from {initial_checkpoint}", flush=True)
    else:
        model = scvi.model.SCVI(
            train_data,
            n_hidden=CONFIG["n_hidden"], n_latent=CONFIG["n_latent"],
            n_layers=CONFIG["n_layers"], dropout_rate=CONFIG["dropout_rate"],
            dispersion=CONFIG["dispersion"], gene_likelihood=CONFIG["gene_likelihood"],
            latent_distribution=CONFIG["latent_distribution"],
        )
    learning_rate = float(os.environ.get("TRAINING_LEARNING_RATE", "1e-4" if initial_checkpoint else "1e-3"))
    epochs = int(os.environ.get("TRAINING_EPOCHS", CONFIG["epochs"]))
    from lightning.pytorch.callbacks import Callback
    recovery = destination / 'lightning_recovery'
    recovery.mkdir(exist_ok=True)
    identity=dict(config=CONFIG,input_file=str(source_file),n_cells=n_cells,model_id=model_id,backend=os.environ.get("TRAIN_DEVICE","cuda"))
    prior=recovery/"last.ckpt"
    old=torch.load(prior,map_location="cpu",weights_only=False) if prior.exists() else None
    if old and old.get("retrain_identity")!=identity: raise ValueError("scVI resume identity mismatch")
    start_completed=int(old.get("retrain_completed_epochs",0)) if old else 0
    stop_completed=min(epochs,start_completed+int(os.environ.get("EPOCHS_PER_JOB",str(epochs))))
    class RecoveryCheckpoint(Callback):
        def on_train_start(self,trainer,pl_module):
            if old and "retrain_rng" in old:
                r=old["retrain_rng"];random.setstate(r["python"]);np.random.set_state(r["numpy"]);torch.set_rng_state(r["torch"])
                if r["cuda"]: torch.cuda.set_rng_state_all(r["cuda"])
        def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
            value=outputs["loss"] if isinstance(outputs,dict) else outputs
            if value is not None and not torch.isfinite(value).all(): raise FloatingPointError("Nonfinite scVI loss")
            if batch_idx==0 or batch_idx%100==0:
                print("SCVI_PROGRESS",json.dumps(dict(epoch=trainer.current_epoch+1,step=trainer.global_step,loss=float(value) if value is not None else None)),flush=True)
            if batch_idx==0 or batch_idx%1000==0:gpu_memory.report(trainer.global_step)
        def on_save_checkpoint(self,trainer,pl_module,checkpoint):
            checkpoint["retrain_identity"]=identity
            checkpoint["retrain_completed_epochs"]=trainer.current_epoch+1
            checkpoint["retrain_rng"]=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
        def on_train_epoch_end(self,trainer,pl_module):
            temporary=recovery/"last.tmp.ckpt";trainer.save_checkpoint(str(temporary))
            payload=torch.load(temporary,map_location="cpu",weights_only=False)
            import epoch_checkpoint
            epoch_checkpoint.check_finite(payload["state_dict"]);epoch_checkpoint.check_finite(payload["optimizer_states"])
            os.replace(temporary,recovery/"last.ckpt")
            write_text(destination/"segment_progress.json",json.dumps(dict(completed_epochs=trainer.current_epoch+1,total_epochs=epochs,global_step=trainer.global_step))+"\n")
            if trainer.current_epoch+1>=stop_completed:trainer.should_stop=True
    callback = RecoveryCheckpoint()
    resume = recovery / 'last.ckpt'
    from functools import partial
    base_runner = model._train_runner_cls
    class RecoveryRunner(base_runner):
        def __call__(self):
            self.trainer.fit = partial(self.trainer.fit, ckpt_path=str(resume) if resume.exists() else None, weights_only=False)
            return super().__call__()
    model._train_runner_cls = RecoveryRunner
    model.train(
        max_epochs=epochs, train_size=1.0, validation_size=None,
        batch_size=CONFIG["batch_size"], accelerator=os.environ.get("TRAIN_DEVICE","cuda").replace("cuda","gpu"), devices=1,
        check_val_every_n_epoch=None, early_stopping=False, enable_progress_bar=False,
        plan_kwargs={"lr": learning_rate},
        callbacks=[callback], enable_checkpointing=False,
    )
    final_state=torch.load(resume,map_location="cpu",weights_only=False)
    if int(final_state["retrain_completed_epochs"])<epochs:
        print("SCVI_PARTIAL_EPOCH_BOUNDARY",final_state["retrain_completed_epochs"],flush=True);return
    model.save(destination / "model", overwrite=True, save_anndata=False)
    metadata = {
        **CONFIG, "model_id": model_id, "model_index": index,
        "sampling_seed": seed, "requested_pretraining_cells": n_cells,
        "used_pretraining_cells": int(keep.sum()), "zero_panel_cells_removed": int((~keep).sum()),
        "panel_genes": len(panel), "parameter_count": sum(p.numel() for p in model.module.parameters()),
        "input_file": str(source_file), "scvi_version": scvi.__version__,
        "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name(0) if os.environ.get("TRAIN_DEVICE","cuda")=="cuda" else "CPU",
        "training_split": "all available nonzero-panel cells; no checkpoint selection",
        "initial_checkpoint": initial_checkpoint,
        "effective_learning_rate": learning_rate,
        "effective_epochs": epochs,
    }
    write_text(destination / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    write_text(destination / "_SUCCESS", "complete\n")
    print(json.dumps(metadata, indent=2), flush=True)


def embed(index: int, overwrite: bool) -> None:
    import scvi

    seed, n_cells = resolve(index)
    seed = int(os.environ.get("TRAINING_SEED", seed))
    n_cells = int(os.environ.get("TRAINING_N_CELLS", n_cells))
    model_id = os.environ.get("PRETRAINING_UMI_MODEL_ID", f"sctab_seed{seed}_n{n_cells}_scvi")
    checkpoint_root = Path(os.environ.get("PRETRAINING_UMI_CHECKPOINT_ROOT", CHECKPOINT_ROOT))
    output_root = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", OUTPUT_ROOT))
    checkpoint = checkpoint_root / model_id
    destination = output_root / model_id
    if (destination / "_SUCCESS").exists() and not overwrite:
        print(f"Reusing complete representation {model_id}", flush=True)
        return
    if not (checkpoint / "_SUCCESS").exists():
        raise FileNotFoundError(f"Incomplete checkpoint: {model_id}")
    destination.mkdir(parents=True, exist_ok=True)
    panel = genes()
    data, cells, matched = dogma_panel(panel)
    scvi.model.SCVI.setup_anndata(data)
    # scvi-tools forwards this value to Lightning's `devices` argument; `1`
    # requests one visible GPU, whereas `0` means zero devices and is invalid.
    model = scvi.model.SCVI.load(checkpoint / "model", adata=data, accelerator=os.environ.get("TRAIN_DEVICE","cuda").replace("cuda","gpu"), device=1)
    values = np.asarray(model.get_latent_representation(data, batch_size=CONFIG["batch_size"]), dtype=np.float32)
    if values.shape != (21_524, CONFIG["n_latent"]) or not np.isfinite(values).all():
        raise ValueError(f"Invalid scVI representation: {values.shape}")
    score_file = destination / "embeddings.f32"
    temporary = score_file.with_suffix(".f32.tmp")
    np.asarray(values, dtype="<f4", order="C").tofile(temporary)
    os.replace(temporary, score_file)
    write_text(destination / "embeddings.dims", f"{values.shape[0]}\t{values.shape[1]}\n")
    write_text(destination / "cells.txt", "\n".join(cells) + "\n")
    metadata = {
        "model_id": model_id, "model_index": index, "sampling_seed": seed,
        "pretraining_cells": n_cells, "dogma_cells": len(cells),
        "representation_dimension": values.shape[1], "pooling": "scVI posterior mean latent z",
        "panel_genes": len(panel), "dogma_matched_panel_genes": matched,
        "embedding_sha256": sha256(score_file),
    }
    write_text(destination / "metadata.json", json.dumps(metadata, indent=2) + "\n")
    write_text(destination / "_SUCCESS", metadata["embedding_sha256"] + "\n")
    print(json.dumps(metadata, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "embed"))
    parser.add_argument("--model-index", required=True, type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if os.environ.get("TRAIN_DEVICE","cuda")=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    (train if args.stage == "train" else embed)(args.model_index, args.overwrite)


if __name__ == "__main__":
    main()
