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
└── 09_plot_figures.py       # Figure 6 and S21
```

Models: [PRnet](pipeline/prnet.py) · [STATE](third_party/state/tx/models/state_transition.py), with its [SE encoder](third_party/state/emb/nn/model.py).

Methods: [IMS optimizer](pipeline/optimizer.py) · [Random, BADGE and frozen ITERPERT](pipeline/runtime.py) · [BADGE helpers](pipeline/selection.py). Frozen ITERPERT retains the pilot representation throughout acquisition. Both models support all four methods.

## Reproducing the Figure 6 acquisition sequence

Before online training, the [planner](pipeline/05_plan.py) repeatedly selects the
feasible batch with the highest predicted information gain per cell, updating
the cell counts after each selection. It then refines the full 500,000-cell
sequence using 30,000 local search iterations. PRnet and STATE share the
resulting 282 batches across training seeds.

The original analysis compared four search runs using cumulative predicted
gain. Three initializations ranked batches by gain per cell, total gain,
or gain divided by the square root of batch size. A fourth initialization
used a knapsack solution that failed the feasibility check, so it reused
the gain-per-cell sequence with a different search seed. This fourth run
had the highest predicted gain. The planner replays that run directly
with seed 202611223, selected in the original comparison. The saved plan
and model results are unchanged.

Run `python -m unittest discover -s tests -p test_plan.py` to compare the
ordered batches with the archived plan using the supplied coefficients.

## Run

Use Python 3.12. `rebuild.py` runs the numbered stages with the required setup; `prepare` includes encoding and `fit` includes planning.

```sh
cd figure_6_S21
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

Regenerate Figure 6 B–H and Figure S21 from the saved numerical inputs:

```sh
python rebuild.py figures
```

Outputs: `results/figures/` and `results/supplementary_figures/`. Use `--output PATH` for another destination. The assembled Figure 6 retains the manuscript PowerPoint layout.

## Results

[Figures](results/figures/) · [Supplementary figures](results/supplementary_figures/) · [Configuration](config/)

Static, import and synthetic checks passed; the full raw-data-to-training rebuild remains untested. Figure generation uses preserved numerical outputs and does not run model training or prediction.

Numerical reproduction inputs are in `inputs/`. [Fitted model coefficients](model/coefficients.json) and their [equation](model/README.md) are included.
