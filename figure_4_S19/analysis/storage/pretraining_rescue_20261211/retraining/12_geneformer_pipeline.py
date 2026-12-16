#!/usr/bin/env python
"""Train an official-architecture Geneformer V1 MLM from scratch and embed DOGMA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
import gpu_memory
import allocation_budget
from torch.utils.data import DataLoader, Dataset
from transformers import BertConfig, BertForMaskedLM
import epoch_checkpoint
import resumable_batches
import time


LAB_ROOT = Path("@ROOT@")
ROOT = Path("@ROOT@/storage/pretraining_rescue_20261211")
LAYER = LAB_ROOT / "foundation_panelB_gpu_transfer_bundle/Application/Layer 1A"
DICTIONARY_ROOT = LAYER / "models/geneformer_v1_10m/geneformer/gene_dictionaries_30m"
TOKEN_FILE = DICTIONARY_ROOT / "token_dictionary_gc30M.pkl"
MEDIAN_FILE = DICTIONARY_ROOT / "gene_median_dictionary_gc30M.pkl"
PANEL_FILE = ROOT / "manifests/pca/sctab_hvg_2000.tsv"
CHECKPOINT_ROOT = ROOT / "outputs/cell_extension_12800k/geneformer_checkpoints"
OUTPUT_ROOT = ROOT / "outputs/cell_extension_12800k/dogma_geneformer_representations"
DOGMA_FILE = LAB_ROOT / "work/dogma_seq/pca_scaling_pipeline/outputs/01_umi_matrices/01_umi_rho100_rep01.h5ad"
COMMON_CELLS_FILE = LAB_ROOT / "work/dogma_seq/pca_scaling_pipeline/outputs/03_umi_scaling/03_common_cells.txt"
SIZES = (2_220, 4_440, 8_880, 17_760, 35_520, 71_040, 142_080, 222_000)
CONFIG = {
    "model_seed": 20260821, "epochs": 10, "batch_size": 64,
    "mask_ratio": 0.15, "max_length": 1200, "learning_rate": 1e-4,
    "weight_decay": 0.01, "warmup_fraction": 0.05, "gradient_clip": 1.0,
    "hidden_size": 256, "num_hidden_layers": 6, "num_attention_heads": 4,
    "intermediate_size": 512, "hidden_dropout_prob": 0.02,
    "attention_probs_dropout_prob": 0.02,
    "objective": "Geneformer V1 rank-value encoding with masked-language modeling",
    "architecture": "official Geneformer V1-10M BERT configuration, random initialization",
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




def set_seed(seed: int | None = None) -> None:
    seed = CONFIG["model_seed"] if seed is None else seed
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if os.environ.get("TRAIN_DEVICE","cuda")=="cuda": torch.use_deterministic_algorithms(True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp"); temporary.write_text(value); os.replace(temporary, path)


def dictionaries() -> tuple[list[str], np.ndarray, np.ndarray, int, int]:
    panel = pd.read_csv(PANEL_FILE, sep="\t")["feature_id"].astype(str).tolist()
    token_dictionary = pickle.load(TOKEN_FILE.open("rb"))
    median_dictionary = pickle.load(MEDIAN_FILE.open("rb"))
    keep = [gene for gene in panel if gene in token_dictionary and gene in median_dictionary and median_dictionary[gene] > 0]
    if len(keep) < 1_800:
        raise ValueError(f"Too few panel genes in official Geneformer dictionaries: {len(keep)}")
    tokens = np.asarray([token_dictionary[gene] for gene in keep], dtype=np.int64)
    medians = np.asarray([median_dictionary[gene] for gene in keep], dtype=np.float32)
    return keep, tokens, medians, int(token_dictionary["<pad>"]), int(token_dictionary["<mask>"])


class RankDataset(Dataset):
    def __init__(self, matrix: sp.csr_matrix, totals: np.ndarray, tokens: np.ndarray, medians: np.ndarray):
        self.matrix, self.totals, self.tokens, self.medians = matrix, totals, tokens, medians
    def __len__(self): return self.matrix.shape[0]
    def __getitem__(self, index):
        start, end = self.matrix.indptr[index:index + 2]
        columns, counts = self.matrix.indices[start:end], self.matrix.data[start:end]
        scores = counts * (10_000.0 / max(float(self.totals[index]), 1.0)) / self.medians[columns]
        order = np.argsort(-scores, kind="stable")[:CONFIG["max_length"]]
        return torch.from_numpy(self.tokens[columns[order]].astype(np.int64, copy=False))


class MLMCollator:
    def __init__(self, pad: int, mask: int): self.pad, self.mask = pad, mask
    def __call__(self, rows):
        width = max(len(row) for row in rows)
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long)
        attention = torch.zeros_like(ids)
        for i, row in enumerate(rows): ids[i, :len(row)] = row; attention[i, :len(row)] = 1
        labels = ids.clone(); selected = (torch.rand(ids.shape) < CONFIG["mask_ratio"]) & attention.bool()
        for i in range(len(rows)):
            if not selected[i].any(): selected[i, torch.randint(0, len(rows[i]), (1,))] = True
        labels[~selected] = -100
        replace = (torch.rand(ids.shape) < 0.8) & selected
        ids[replace] = self.mask
        # Geneformer uses gene-token corruption; the remaining 20% are left unchanged.
        return {"input_ids": ids, "attention_mask": attention, "labels": labels}


def model_config(pad: int) -> BertConfig:
    return BertConfig(
        vocab_size=25_426, pad_token_id=pad, max_position_embeddings=2048,
        hidden_size=CONFIG["hidden_size"], num_hidden_layers=CONFIG["num_hidden_layers"],
        num_attention_heads=CONFIG["num_attention_heads"], intermediate_size=CONFIG["intermediate_size"],
        hidden_act="relu", hidden_dropout_prob=CONFIG["hidden_dropout_prob"],
        attention_probs_dropout_prob=CONFIG["attention_probs_dropout_prob"], type_vocab_size=2,
    )


def load_sctab(seed: int, n_cells: int, genes: list[str]):
    path = Path(os.environ.get(
        "PRETRAINING_UMI_INPUT",
        ROOT / f"data/nested_raw/seed_{seed}/sctab_seed{seed}_n{n_cells}_raw.h5ad",
    ))
    source = ad.read_h5ad(path)
    if source.n_obs != n_cells or source.n_vars not in (2_000, 19_331):
        raise ValueError(f"Unexpected Geneformer source matrix: {source.shape}")
    if source.n_vars == 2_000:
        if "retained_total_umi" not in source.obs:
            raise ValueError("Compact UMI input lacks whole-transcriptome retained totals")
        totals = source.obs["retained_total_umi"].to_numpy(dtype=np.float32)
    else:
        totals = np.asarray(source.X.sum(axis=1)).ravel().astype(np.float32)
    matrix = sp.csr_matrix(source[:, genes].X, dtype=np.float32); matrix.eliminate_zeros()
    keep = np.diff(matrix.indptr) > 0
    return path, matrix[keep], totals[keep], int((~keep).sum())


def load_dogma(genes: list[str]):
    source = ad.read_h5ad(DOGMA_FILE)
    cells = pd.Index(COMMON_CELLS_FILE.read_text().splitlines(), dtype=str)
    positions = source.obs_names.get_indexer(cells)
    counts = sp.csr_matrix(source.X[positions], dtype=np.float32)
    totals = np.asarray(counts.sum(axis=1)).ravel().astype(np.float32)
    source_genes = source.var["ensembl_id"].astype(str).to_numpy(); lookup = {g: i for i, g in enumerate(genes)}
    rows, columns = [], []
    for row, gene in enumerate(source_genes):
        if gene in lookup: rows.append(row); columns.append(lookup[gene])
    mapping = sp.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(source.n_vars, len(genes)))
    matrix = sp.csr_matrix(counts @ mapping, dtype=np.float32); matrix.eliminate_zeros()
    if len(cells) != 21_524 or np.any(positions < 0) or np.any(np.diff(matrix.indptr) == 0):
        raise ValueError("Invalid DOGMA cell bank")
    return matrix, totals, cells, len(set(source_genes).intersection(genes))


def cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup: return max(step, 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * min(max(progress, 0), 1)))


def train(index: int, overwrite: bool, workers: int) -> None:
    seed, n_cells = resolve(index)
    seed = int(os.environ.get("TRAINING_SEED", seed)); n_cells = int(os.environ.get("TRAINING_N_CELLS", n_cells))
    model_id = os.environ.get("PRETRAINING_UMI_MODEL_ID", f"sctab_seed{seed}_n{n_cells}_geneformer")
    checkpoint_root = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", CHECKPOINT_ROOT))
    destination = checkpoint_root / model_id
    if (destination / "_SUCCESS").exists() and not overwrite:
        print(f"Reusing {model_id}", flush=True); return
    destination.mkdir(parents=True, exist_ok=True); set_seed(CONFIG["model_seed"])
    genes, tokens, medians, pad, mask = dictionaries()
    source_file, matrix, totals, removed = load_sctab(seed, n_cells, genes)
    dataset = RankDataset(matrix, totals, tokens, medians)
    loader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, collate_fn=MLMCollator(pad, mask), num_workers=workers, pin_memory=True)
    device = torch.device(os.environ.get("TRAIN_DEVICE","cuda")); model = BertForMaskedLM(model_config(pad)).to(device)
    initial_checkpoint = os.environ.get("INITIAL_CHECKPOINT")
    if initial_checkpoint:
        initial = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(initial["model"], strict=True)
        print(f"Initialized from {initial_checkpoint}", flush=True)
    learning_rate = float(os.environ.get("TRAINING_LEARNING_RATE", CONFIG["learning_rate"]))
    epochs = int(os.environ.get("TRAINING_EPOCHS", CONFIG["epochs"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=CONFIG["weight_decay"])
    total_steps = epochs * len(loader); warmup = max(1, int(total_steps * CONFIG["warmup_fraction"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine(step, total_steps, warmup))
    resume_file = destination / "checkpoint_last.pt"
    identity = dict(model_id=model_id, config=CONFIG, epochs=epochs, total_steps=total_steps, learning_rate=learning_rate, input_file=str(source_file))
    # Version this loading protocol so resumes cannot mix incompatible shuffle/masking states.
    identity['batch_protocol']='indexed_epoch_batches_v1'
    identity['device_backend']=os.environ.get('TRAIN_DEVICE','cuda')
    identity['precision']=os.environ.get('GENEFORMER_PRECISION','fp32')
    if device.type=='cuda':identity['deterministic_algorithms']=True
    start_epoch, history, progress = 0, [], None
    if resume_file.exists() and not overwrite:
        start_epoch, history = epoch_checkpoint.restore(resume_file, model, optimizer, scheduler, identity)
        progress=torch.load(resume_file,map_location='cpu',weights_only=False).get('progress')
        print(f"Resuming {model_id} epoch={start_epoch+1} next_batch={progress['next_batch'] if progress else 0}",flush=True)
    print('COMPUTE_PRECISION',os.environ.get('GENEFORMER_PRECISION','fp32'),flush=True)
    microbatch=int(os.environ.get('MICROBATCH_SIZE','8'))
    seconds=float(os.environ.get('SEGMENT_SECONDS','2400'))
    max_batches=int(os.environ.get('MAX_BATCHES_PER_JOB','1000000000'))
    allocation_end=allocation_budget.allocation_end_time()
    print('ALLOCATION_END',allocation_end,'CHECKPOINT_INTERVAL',seconds,flush=True)
    started=time.monotonic();processed=0
    for epoch in range(start_epoch,epochs):
        offset=int(progress['next_batch']) if progress else 0
        weighted_loss=float(progress['weighted_loss']) if progress else 0.0
        masked=int(progress['masked']) if progress else 0
        epoch_loader=resumable_batches.loader(dataset,MLMCollator(pad,mask),CONFIG['batch_size'],CONFIG['model_seed'],epoch,offset,workers)
        model.train()
        for batch_index,batch in enumerate(epoch_loader,offset+1):
            optimizer.zero_grad(set_to_none=True)
            loss_sum,count=resumable_batches.micro_backward(model,batch,microbatch,device,lambda:torch.autocast(device.type,dtype=torch.bfloat16,enabled=os.environ.get('GENEFORMER_PRECISION','fp32')=='bf16'))
            if not __import__('math').isfinite(loss_sum) or count <= 0: raise FloatingPointError(f'Non-finite loss at epoch {epoch+1}, batch {batch_index}')
            torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['gradient_clip'],error_if_nonfinite=True)
            if processed == 0 or batch_index % 1000 == 0: gpu_memory.report(batch_index)
            optimizer.step();scheduler.step();weighted_loss+=loss_sum;masked+=count;processed+=1
            if batch_index % int(os.environ.get('LOG_EVERY_BATCHES','100')) == 0 or processed==1:
                print(f"{model_id} epoch={epoch+1}/{epochs} batch={batch_index}/{len(loader)} loss={loss_sum/count:.5f} microbatch={microbatch}",flush=True)
            if batch_index < len(loader) and (time.monotonic()-started>=seconds or processed>=max_batches or allocation_budget.deadline_near(allocation_end)):
                progress=dict(next_batch=batch_index,weighted_loss=weighted_loss,masked=masked)
                epoch_checkpoint.save(resume_file,model,optimizer,scheduler,epoch,history,identity,progress)
                write_text(destination/'segment_progress.json',json.dumps(dict(completed_epochs=epoch,total_epochs=epochs,next_batch=batch_index,steps_per_epoch=len(loader),partial=True))+'\n')
                print('SAVED_PARTIAL_SEGMENT',epoch,batch_index,flush=True)
                if allocation_budget.stop_after_checkpoint(allocation_end,processed,max_batches):return
                print('CONTINUING_IN_ALLOCATION',epoch,batch_index,flush=True)
                started=time.monotonic()
        row={'epoch':epoch+1,'masked_cross_entropy':weighted_loss/masked,'masked_tokens':masked}
        history.append(row);progress=None;print(json.dumps(row),flush=True)
        epoch_checkpoint.save(resume_file,model,optimizer,scheduler,epoch+1,history,identity)
        write_text(destination/'segment_progress.json',json.dumps(dict(completed_epochs=epoch+1,total_epochs=epochs,next_batch=0,partial=False))+'\n')
        # End at epoch boundaries too, retaining the existing ten-epoch task ledger.
        if epoch+1<epochs and allocation_budget.stop_after_checkpoint(allocation_end,processed,max_batches):return
        started=time.monotonic()
    model_file = destination / "model.pt"; temporary = destination / "model.pt.tmp"
    torch.save({"model": model.state_dict(), "config": model.config.to_dict()}, temporary); os.replace(temporary, model_file)
    metadata = {**CONFIG, "model_id": model_id, "model_index": index, "sampling_seed": seed,
        "requested_pretraining_cells": n_cells, "used_pretraining_cells": len(dataset), "zero_panel_cells_removed": removed,
        "panel_genes": 2000, "dictionary_matched_panel_genes": len(genes), "parameter_count": sum(p.numel() for p in model.parameters()),
        "input_file": str(source_file), "token_dictionary": str(TOKEN_FILE), "median_dictionary": str(MEDIAN_FILE),
        "torch_version": torch.__version__, "cuda_device": torch.cuda.get_device_name(0) if os.environ.get("TRAIN_DEVICE","cuda")=="cuda" else "CPU", "history": history,
        "initial_checkpoint": initial_checkpoint, "effective_learning_rate": learning_rate, "effective_epochs": epochs,
        "compute_precision": os.environ.get("GENEFORMER_PRECISION","fp32"), "microbatch_size": microbatch, "effective_batch_size": CONFIG["batch_size"], "batch_protocol": "indexed_epoch_batches_v1", "gradient_accumulation": "masked-token weighted",
        "checkpoint_sha256": sha256(model_file)}
    write_text(destination / "metadata.json", json.dumps(metadata, indent=2) + "\n"); write_text(destination / "_SUCCESS", metadata["checkpoint_sha256"] + "\n")


def embed(index: int, overwrite: bool, workers: int) -> None:
    seed, n_cells = resolve(index)
    seed = int(os.environ.get("TRAINING_SEED", seed)); n_cells = int(os.environ.get("TRAINING_N_CELLS", n_cells))
    model_id = os.environ.get("PRETRAINING_UMI_MODEL_ID", f"sctab_seed{seed}_n{n_cells}_geneformer")
    checkpoint_root = Path(os.environ.get("PRETRAINING_UMI_CHECKPOINT_ROOT", CHECKPOINT_ROOT))
    output_root = Path(os.environ.get("PRETRAINING_UMI_OUTPUT_ROOT", OUTPUT_ROOT))
    checkpoint = checkpoint_root / model_id; destination = output_root / model_id
    if (destination / "_SUCCESS").exists() and not overwrite: print(f"Reusing {model_id} embedding", flush=True); return
    if not (checkpoint / "_SUCCESS").exists(): raise FileNotFoundError(f"Incomplete checkpoint: {model_id}")
    destination.mkdir(parents=True, exist_ok=True); genes, tokens, medians, pad, _ = dictionaries()
    matrix, totals, cells, matched = load_dogma(genes); dataset = RankDataset(matrix, totals, tokens, medians)
    def collate(rows):
        width = max(len(row) for row in rows); ids = torch.full((len(rows), width), pad, dtype=torch.long); attention = torch.zeros_like(ids)
        for i, row in enumerate(rows): ids[i, :len(row)] = row; attention[i, :len(row)] = 1
        return ids, attention
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate, num_workers=workers, pin_memory=True)
    saved = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=False)
    model = BertForMaskedLM(BertConfig.from_dict(saved["config"])); model.load_state_dict(saved["model"]); model.cuda().eval()
    values = np.zeros((len(dataset), CONFIG["hidden_size"]), dtype=np.float32); offset = 0
    with torch.inference_mode():
        for ids, attention in loader:
            ids, attention = ids.cuda(non_blocking=True), attention.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model.bert(input_ids=ids, attention_mask=attention).last_hidden_state
                pooled = (hidden * attention.unsqueeze(-1)).sum(1) / attention.sum(1, keepdim=True)
                pooled = torch.nn.functional.normalize(pooled, dim=1)
            block = pooled.float().cpu().numpy(); values[offset:offset+len(block)] = block; offset += len(block)
    if offset != 21_524 or not np.isfinite(values).all(): raise ValueError("Invalid Geneformer embeddings")
    score_file = destination / "embeddings.f32"; temporary = destination / "embeddings.f32.tmp"
    np.asarray(values, dtype="<f4", order="C").tofile(temporary); os.replace(temporary, score_file)
    write_text(destination / "embeddings.dims", f"{values.shape[0]}\t{values.shape[1]}\n"); write_text(destination / "cells.txt", "\n".join(cells) + "\n")
    metadata = {"model_id": model_id, "model_index": index, "sampling_seed": seed, "pretraining_cells": n_cells,
        "dogma_cells": len(cells), "representation_dimension": values.shape[1], "pooling": "mean final-layer token embedding, L2 normalized",
        "dogma_matched_dictionary_panel_genes": matched, "embedding_sha256": sha256(score_file)}
    write_text(destination / "metadata.json", json.dumps(metadata, indent=2) + "\n"); write_text(destination / "_SUCCESS", metadata["embedding_sha256"] + "\n")


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("stage", choices=("train", "embed")); parser.add_argument("--model-index", required=True, type=int)
    parser.add_argument("--num-workers", type=int, default=4); parser.add_argument("--overwrite", action="store_true"); args = parser.parse_args()
    if os.environ.get("TRAIN_DEVICE","cuda")=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required")
    (train if args.stage == "train" else embed)(args.model_index, args.overwrite, args.num_workers)


if __name__ == "__main__": main()
