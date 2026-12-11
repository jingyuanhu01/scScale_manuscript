# Figure 6: virtual-cell acquisition pipeline

This package matches **CELL_Scaling_law-5.pdf**, Figure 6 (page 18), Methods (pages 41–43), and calibration Figure S21 (page 64). The main version uses **4,000 shared warm-up cells + 496,000 policy-selected cells = 500,000 added cells**. The later zero-warm-up experiment is a separate [variant](variants/no_warmup/README.md).

| Stage | Meaning | Inputs kept outside Git | Outputs |
|---|---|---|---|
| [01_model_fitting](01_model_fitting/README.md) | Fit the IMS acquisition law | 384 PRnet calibration trajectories across 12 calibration burn-ins | Frozen scaling, coverage and similarity coefficients; calibration diagnostics |
| [02_pilot_burnin](02_pilot_burnin/README.md) | Train PRnet and STATE starting predictors | 153,338 treated cells from 4 lines × 36 drugs, controls and cached embeddings | Model + optimizer + RNG checkpoints; training diagnostics |
| [03_online_training](03_online_training/README.md) | Shared warm-up, then online selection/training and evaluation | Fixed pilot checkpoints, 2,545 eligible pools, exact orders and held-out references | 24 runs: 2 models × 4 methods × 3 seeds; Figure 6 B–H |

Stage 1 fits the **acquisition law**, not the response predictor. It already has its own calibration burn-ins. Stages 1 and 2 provide distinct inputs to stage 3. No calibration coefficients are refitted during online acquisition.

## What is committed

Scientific code, configuration/provenance, saved figures and result summaries. Expression matrices, cell UID ledgers, model weights, data archives, caches and execution workspaces are ignored. `provenance/source_map.json` records the exact source and SHA-256 of staged historical code and results. The new download/workspace/replay helpers are clearly separate from those historical sources.

The package was assembled from existing files. **No fitting, training, inference, or plotting rerun was performed for this cleanup.** Validation is static syntax, file hashes, configuration checks and matching manuscript numbers. New entry points have not been end-to-end executed.

## Download and prepare

Use Python 3.12. The recorded original environment is in [manifests/environment.json](manifests/environment.json); `requirements.txt` lists the direct dependencies. PyTorch 2.7.1 CPU or the original CUDA 12.6 build can be installed through the appropriate PyTorch index. The published driver uses CPU and never submits cluster jobs.

```sh
cd figure_6
python -m pip install -r requirements.txt
# Anonymous download from Hugging Face, pinned to the original source revision.
python scripts/download_data.py
# Inspect the request without downloading ~317 GiB:
python scripts/download_data.py --dry-run
# Or download only the public metadata:
python scripts/download_data.py --metadata-only
# Static checks; no analysis runs:
python scripts/check_package.py
```

[Tahoe-100M is public](https://huggingface.co/datasets/tahoebio/Tahoe-100M). The downloader requires **no Harvard access, SSH configuration, Hugging Face login or token**. It explicitly disables token use. Repeating the command reuses the Hugging Face download cache. Data go under `.cache/public_tahoe/`, outside Git.

### Reproduction status

The [preprocessing trace](preprocessing/README.md) now documents 15 stages, with 97 recovered Python source snapshots, historical audit receipts, exact seeds and input dependencies. [Remaining open items](preprocessing/OPEN_ITEMS.md) distinguish unresolved provenance from portability work.

The public download supplies the original raw dataset. The historical scientific scripts are preserved, but their preparation chain still references prior experiment intermediates: cell partitions and orders, normalized pools, control embeddings and calibration inputs. **A complete portable raw-Tahoe-to-training-input builder is not yet provided.** Therefore this package currently provides the code, saved results and public source downloader, not a verified end-to-end public reproduction pipeline. No scientific reruns were performed during packaging.

### Optional recovery from locally available preserved artifacts

The following is a separate archival recovery facility, not a requirement for downloading Tahoe. `manifests/archives.json` records our preserved artifact checksums and original storage locations. If those two archives are already available locally, arrange them under `ARCHIVE_ROOT/shared4k/` and `ARCHIVE_ROOT/base/`, each with its `MANIFEST.json` and payload. No network transfer or authentication is performed by the workspace builder.

```sh
python scripts/prepare_workspace.py --archive-root ARCHIVE_ROOT --work .work/reference --mode reference
python scripts/run.py figures --work .work/reference --dry-run
```

The builder verifies all archived payload hashes, resolves historical paths inside a new workspace, and overlays the published scientific code. Do not run historical scripts directly from their stage `code/` folders; they depend on the original layout. The `run.py` entry points for `fit`, `burnin`, `online` and `figures` operate only on this reconstructed archive workspace. They are not a public raw-data preparation workflow. Training entry points require a new workspace created with `--mode fresh`; no scheduler or GPU allocation is requested automatically.

## Results and interpretation

[Manuscript Figure 6](03_online_training/results/Figure6_manuscript_18.pdf) · [Calibration Figure S21](01_model_fitting/results/FigureS21_manuscript_64.pdf) · [Panel source tables](03_online_training/results/).

Panel B uses the fixed full 4,136-pair evaluation cohort described by this manuscript. It is not the later observed-only acquisition analysis. Panel G is the original Mann–Whitney DEG precision, not top-50 precision. Panel H is adaptation-heldout, control-conditioned evaluation; no claim of absence from upstream pretraining is made. Some calibration illustrations predate the final cumulative-8,000 fit and are retained as illustrations, not validation of the final frozen coefficients.

Panel F matches the manuscript: PRnet IMS 129,000 versus Random 198,000 added cells; STATE IMS 44,000 versus Random 69,666.67. Figures and numbers were copied unchanged.
