# Figure 6: virtual cell, no warm-up

The main result uses **153,338 pilot cells, then 500,000 cells selected entirely by the assigned acquisition policy**. There is no shared acquisition prefix and no online training before the first policy selection. All three historical seeds used CPU. The former shared-4k version remains in [Git history](https://github.com/jingyuanhu01/scScale_manuscript/tree/5d74e41/figure_6) and durable lab storage.

## Code structure

```text
figure_6/
├── rebuild.py                 # Single command-line entry point
├── pipeline/
│   ├── download.py            # Anonymous public Tahoe and SE-600M downloads
│   ├── prepare.py             # Fixed splits, gene axis, counts and normalization
│   ├── encode.py              # Frozen SE-600M control embeddings
│   ├── fit.py                 # Acquisition-law fit from saved pilot measurements
│   ├── planner.py             # Optimize the 500k-cell IMS plan
│   ├── optimizer.py           # Constrained allocation optimizer
│   ├── pilot.py               # Pilot burn-in: PRnet / STATE
│   ├── online.py              # Policy selection and online training
│   ├── runtime.py             # Training state, acquisition and fixed pilot features
│   ├── models.py              # PRnet model and adapter
│   ├── sampling.py            # Training minibatch sampling
│   ├── selection.py           # BADGE selection helpers
│   ├── metrics.py             # Full-panel evaluation diagnostics
│   └── gpu_adapter.py         # Optional backend adapter
├── config/                    # Frozen final design, menu and reference IMS plan
├── results/                   # All saved figures and result tables
│   ├── model_fitting/
│   ├── pilot_burnin/
│   ├── acquisition/           # Corrected observed-only acquisition results
│   └── virtual_cell/          # Full-panel prediction results, panels B–H
├── provenance/                # Audits, source hashes and validation receipts
├── tests/                     # Small synthetic checks; no experiments
├── third_party/               # Frozen STATE source and license; no weights
└── requirements.txt
```

The three scientific stages are **model fitting → pilot burn-in → online training**. Public-data preparation precedes them. Frozen ITERPERT uses features from the unchanged pilot, computed on CPU before any acquisition. Its representation is never updated during online training.

## Commands

Use Python 3.12 and install the appropriate PyTorch 2.7.1 CPU/CUDA build plus the dependencies:

```sh
cd figure_6
python -m pip install -r requirements.txt
python rebuild.py verify
python rebuild.py download --dry-run
python rebuild.py download --cache /path/to/cache
python rebuild.py prepare --cache /path/to/cache --work /path/to/rebuild
python rebuild.py fit --work /path/to/rebuild
python rebuild.py burnin --work /path/to/rebuild --model PRnet
python rebuild.py burnin --work /path/to/rebuild --model STATE
python rebuild.py online --work /path/to/rebuild --model PRnet --method iterative --seed 0
```

Repeat online training for `PRnet`/`STATE`, methods `iterative` (IMS), `random`, `badge`, `iterpert_fixed`, and seeds 0–2. These commands explicitly launch the corresponding computation; `verify`, `--help` and download `--dry-run` do not train anything. The scripts never submit scheduler jobs or allocate hardware. CPU is the default and matches the main historical runs. Optional `--device cuda` on preparation/online training uses an already allocated GPU and does not promise numerical equivalence.

Preparation can be split into `--phase metadata`, `extract`, `arrays`, and `encode`, in order. Extraction resumes completed parts. The full public Tahoe download is approximately 317 GiB; the pinned public SE assets add approximately 3 GiB. Assembly needs substantial RAM; peak memory has not been benchmarked. No Harvard SSH or private data archive is needed by the public pipeline.

## Results and storage

Start with the [results index](results/README.md). Acquisition figures evaluate observed combinations; full-panel figures evaluate all 4,136 combinations. These scopes must not be mixed. The old manuscript page containing shared-4k results is not a main result of this version.

Raw data, cell ledgers, embeddings and checkpoints stay outside Git. The work directory contains `metadata/`, `raw/`, `data/`, `fit/`, `pilot/`, and `runs/`. Each online arm keeps one overwritten resumable checkpoint, a final `model.pt`, metric tables and milestone mean predictions. `--save-cells` optionally retains final per-cell predictions. Historical trained models remain in `/n/lab_storage/rongma_lab/Lab/jingyuan/figure6_virtual_cell_20261211/final_models/`; they are not uploaded to GitHub.

## Validation and boundaries

This is a minimal reconstruction of the final experiment from frozen choices and public expression data. It retains the final gene axis, chemical transform, condition identities, action menu, pilot similarity covariates and measured calibration summaries. It does not repeat exploration, calibration trajectory simulations or stopping-rule searches; pilot training uses the recorded 100/428 epochs for PRnet/STATE.

No experiments were rerun during this update. [Validation](provenance/REBUILD_VALIDATION.json) records the static/import/synthetic checks actually performed. A fresh environment installation and the full end-to-end rebuild remain untested. Metadata preparation checks pilot/evaluation UID-set hashes against historical splits. Cross-backend/version bitwise equality is not claimed.

```sh
python -m unittest discover -s tests -v
```

The minimal online evaluator produces full-panel Welch/top-50 diagnostics. The corrected observed-only summaries and Panel G Mann–Whitney analysis are retained as saved results; these training commands do not regenerate those postprocessing outputs or the final figure layouts. [Historical source trace](provenance/README.md).
