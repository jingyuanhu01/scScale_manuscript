# Figure 6: virtual cell, no warm-up

The main result uses **153,338 pilot cells, then 500,000 cells selected entirely by the assigned acquisition policy**. There is no shared acquisition prefix and no online training before the first policy selection. All three historical seeds used CPU. The former shared-4k version remains in [Git history](https://github.com/jingyuanhu01/scScale_manuscript/tree/5d74e41/figure_6) and durable lab storage.

## Code structure

```text
figure_6/
├── rebuild.py                   # Command-line driver, dispatches numbered stages
├── pipeline/
│   ├── 01_download.py           # Public Tahoe + SE-600M assets
│   ├── 02_prepare.py            # Splits, counts and normalization
│   ├── 03_encode.py             # Frozen control embeddings
│   ├── 04_fit.py                # Acquisition-law fitting
│   ├── 05_plan.py               # 500k-cell IMS optimization
│   ├── 06_pilot_burnin.py       # PRnet / STATE pilot training
│   ├── 07_online_training.py    # Policy selection and online training
│   ├── prnet.py                # PRnet model and adapter
│   ├── runtime.py              # Training state and method dispatch
│   ├── selection.py            # BADGE feature and sampling helpers
│   ├── optimizer.py            # IMS constrained allocation solver
│   ├── sampling.py             # Training minibatch sampling
│   ├── metrics.py              # Evaluation diagnostics
│   └── gpu_adapter.py          # Optional GPU adapter
├── third_party/state/          # Frozen STATE implementation (SE and ST)
├── config/                     # Frozen design and reference IMS plan
├── results/                    # All saved figures and tables
│   ├── model_fitting/
│   ├── pilot_burnin/
│   ├── acquisition/
│   └── virtual_cell/
├── provenance/
├── tests/
└── requirements.txt
```

The three scientific stages are **model fitting → pilot burn-in → online training**. Public-data preparation precedes them. Frozen ITERPERT uses features from the unchanged pilot, computed on CPU before any acquisition. Its representation is never updated during online training.

## Included methods and models

These are the implementations used by the final experiment, rather than installations of complete external benchmark repositories.

| Acquisition method | Implementation |
|---|---|
| IMS (`iterative`) | [04_fit.py](pipeline/04_fit.py), [05_plan.py](pipeline/05_plan.py), [optimizer.py](pipeline/optimizer.py); planned-action dispatch in [runtime.py](pipeline/runtime.py) |
| Random (`random`) | Uniform selection among currently feasible menu actions in [runtime.py](pipeline/runtime.py) |
| BADGE (`badge`) | Regression-kernel features, posterior transform and D² selection in [runtime.py](pipeline/runtime.py) and [selection.py](pipeline/selection.py) |
| Frozen ITERPERT (`iterpert_fixed`) | Pilot-feature freezing and distance-based selection in [runtime.py](pipeline/runtime.py); no representation updates during acquisition |

| Virtual-cell model | Implementation |
|---|---|
| PRnet | Model classes and adapter in [prnet.py](pipeline/prnet.py) |
| STATE | State Transition model in [state_transition.py](third_party/state/tx/models/state_transition.py), with frozen SE control embeddings from [model.py](third_party/state/emb/nn/model.py) |

Both models are wired into pilot burn-in and online training, and both support all four acquisition methods. Experimental architecture is retained in `config/architecture.json`. The STATE source and license are vendored; trained PRnet/STATE checkpoints remain on lab storage, and pretrained SE assets are fetched by the public downloader.

The numbered files contain the stage implementations. Use `rebuild.py` to run them with the correct imports and work-directory setup; the CLI commands below are unchanged. `prepare` runs stages 02–03 and `fit` runs stages 04–05. Shared helpers are unnumbered because they support several stages.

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
