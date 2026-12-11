# Figure 6: minimal virtual-cell rebuild

One driver, `rebuild.py`, rebuilds the final manuscript protocol: **4,000 shared warm-up cells + 496,000 policy-selected cells**. Historical exploration is not on the execution path. The later zero-warm-up results remain under `variants/no_warmup/`.

The three scientific stages are:

1. **Fit the acquisition law** from saved pilot-calibration measurements, then optimize the final IMS plan on the fixed action menu.
2. **Pilot burn-in:** train PRnet or STATE on the fixed 153,338-cell pilot, using the recorded 100/428 stopping epochs.
3. **Online training:** shared warm-up, then IMS (`iterative`), Random, BADGE or frozen ITERPERT, with seeds 0–2.

The fixed gene axis, condition identities, structural transform, action menu and measured calibration summaries are retained as experimental configuration/results. This rebuild deliberately does not repeat gene-panel exploration, condition searches, calibration trajectory simulations, model comparisons, CPU timing searches or plateau selection. It rebuilds the final experiment from those frozen choices and public Tahoe expression data. No private archive or Harvard login is required.

## Commands

Use Python 3.12 in a new environment. Install the appropriate CPU or CUDA build of PyTorch 2.7.1, then the remaining dependencies:

```sh
cd figure_6
python -m pip install -r requirements.txt
python rebuild.py verify

# Public Tahoe and pinned public SE-600M inference assets; no login/token.
python rebuild.py download --dry-run
python rebuild.py download --cache /path/to/cache

# Rebuild inputs. Run on a machine with enough RAM and disk for the public dataset.
python rebuild.py prepare --cache /path/to/cache --work /path/to/rebuild

# The three final stages:
python rebuild.py fit --work /path/to/rebuild
python rebuild.py burnin --work /path/to/rebuild --model PRnet
python rebuild.py burnin --work /path/to/rebuild --model STATE
python rebuild.py online --work /path/to/rebuild --model PRnet --method iterative --seed 0
```

Repeat `online` for the desired model, method and seed. All paths supplied above are user-owned output/cache directories. The scripts never submit jobs or request hardware. Training is explicit; invoking `verify`, `--help` or `download --dry-run` does not train anything.

Preparation can be split into `--phase metadata`, `extract`, `arrays`, and `encode`, in that order. Expression extraction resumes completed parts. `prepare --phase encode --device cuda` uses a GPU you have already allocated. The default encoder runs on CPU. `online --device cuda` preserves the original optional GPU adapter; the historical online runs used CPU for seeds 0–1 and GPU for seed 2. Choosing a different backend does not promise bitwise-identical results.

The full Tahoe source is approximately 317 GiB; SE inference assets add approximately 3 GiB. Extraction processes shards in 32 parts, then assembles a sparse count matrix in memory. This is a large-memory preprocessing job, not a laptop-sized example; its peak memory has not been benchmarked during this cleanup. Raw counts, cell ledgers, embeddings and checkpoints stay outside Git.

## Outputs and storage

The work directory contains `metadata/`, `raw/`, `data/`, `fit/`, `pilot/`, and `runs/`. `fit/PARAMETERS.json` feeds `fit/ITERATIVE_PLAN.csv`, which is consumed by online training. Pilot checkpoints feed the online model initialization. Frozen policy-similarity covariates remain those of the manuscript calibration; changing those inputs defines a new experiment.

Each online arm writes metric tables, milestone mean predictions, one overwritten resumable checkpoint, and a compact final `model.pt`. It does not retain every intermediate checkpoint or per-cell prediction. Add `--save-cells` only if the final per-cell predictions are needed. The published manuscript figures and tables remain unchanged under the three numbered result folders.

[Figure6](03_online_training/results/Figure6_manuscript_18.pdf) · [Calibration figure](01_model_fitting/results/FigureS21_manuscript_64.pdf) · [Saved panel results](03_online_training/results/) · [Historical source trace](provenance/README.md)

## Validation and boundaries

This cleanup assembled and checked the code; it did **not** execute the full raw-data rebuild, fit, encoder inference, pilot training or online experiment. See `provenance/REBUILD_VALIDATION.json` for checks actually performed. Synthetic tests use invented cells and small allocation problems:

```sh
python -m unittest discover -s tests -v
```

During a future rebuild, metadata preparation checks every evaluation split and every pilot split against hashes of the archived UID sets. A disagreement stops preparation. The inherited evaluation branch is now explicit and was reconciled against the saved final lists. The ordered 1,977-gene list is frozen; reproducing the original feasibility gene audit is not required. Original source snapshots and detours remain available in Git history and durable lab storage, rather than in the active scripts.

The saved figures report the original runs. New numerical outputs are not silently substituted for them. Cross-version/backend bitwise equality, full clean-environment installation, and end-to-end reproduction have not been established by these static and synthetic checks. The online evaluator includes the historical Welch/top-50 diagnostics; the saved manuscript Panel G remains the original Mann–Whitney analysis and is not regenerated by these training commands.
