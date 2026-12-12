# Figure 6: virtual cell

Fit the acquisition law, train on a 153,338-cell pilot, then acquire 500,000 cells using IMS, Random, BADGE or frozen ITERPERT.

## Pipeline

```text
pipeline/
├── 01_download.py           # Public Tahoe and SE assets
├── 02_prepare.py            # Splits and preprocessing
├── 03_encode.py             # Control embeddings
├── 04_fit.py                # Acquisition-law fitting
├── 05_plan.py               # IMS allocation plan
├── 06_pilot_burnin.py       # Pilot training
├── 07_online_training.py    # Acquisition and online training
├── 08_generate_results.py   # Numerical summaries
└── 09_plot_figures.py       # Figure 6 and S22
```

Models: [PRnet](pipeline/prnet.py) · [STATE](third_party/state/tx/models/state_transition.py), with its [SE encoder](third_party/state/emb/nn/model.py).

Methods: [IMS optimizer](pipeline/optimizer.py) · [Random, BADGE and frozen ITERPERT](pipeline/runtime.py) · [BADGE helpers](pipeline/selection.py). Frozen ITERPERT retains the pilot representation throughout acquisition. Both models support all four methods.

## Run

Use Python 3.12. `rebuild.py` runs the numbered stages with the required setup; `prepare` includes encoding and `fit` includes planning.

```sh
cd figure_6
pip install -r requirements.txt
python rebuild.py verify
python rebuild.py download --cache /path/to/cache
python rebuild.py prepare --cache /path/to/cache --work /path/to/work
python rebuild.py fit --work /path/to/work
python rebuild.py burnin --work /path/to/work --model PRnet
python rebuild.py online --work /path/to/work --model PRnet --method iterative --seed 0
```

Repeat for models `PRnet`/`STATE`, methods `iterative` (IMS), `random`, `badge`, `iterpert_fixed`, and seeds `0–2`. Public downloads need approximately 320 GiB; preprocessing requires substantial RAM. Data and checkpoints stay outside Git.

## Figures

Regenerate Figure 6 B–H and Figure S22 from the saved numerical inputs:

```sh
python rebuild.py figures
```

Outputs: `results/figures/` and `results/supplementary_figures/`. Use `--output PATH` for another destination. The assembled Figure 6 retains the manuscript PowerPoint layout.

## Results

[Figures](results/figures/) · [Supplementary figures](results/supplementary_figures/) · [Configuration](config/) · [Provenance](provenance/README.md)

Static, import and synthetic checks passed; the full raw-data-to-training rebuild remains untested. Figure generation uses preserved numerical outputs and does not run model training or prediction. [Validation details](provenance/REBUILD_VALIDATION.json).

Numerical reproduction inputs are in `inputs/`. [Fitted model coefficients](model/coefficients.json) and their [equation](model/README.md) are included.
