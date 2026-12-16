# Upstream source guide

The fast paths in [README](README.md) reproduce the plots and numerical fits. This directory also contains the research workers for building the underlying experiments. The workers require prepared data and run-specific manifests. Rebuilding the historical cohorts and training all weights from an empty directory has not been tested.

## Directory setup

From the figure directory, run `python materialize.py /absolute/path/to/new-run`. The destination must be new. This expands the path templates and validates Python syntax and JSON. It does not submit jobs. Set the following variables in a shell, substituting your chosen run directory.

```sh
ROOT=/absolute/path/to/new-run
PRE="$ROOT/work/pretraining_cell_scaling"
F="$ROOT/work/figure4_12800k_10k_20261211"
RUN="$ROOT/storage/figure4_12800k_10k_20261211"
```

The workers expect POSIX paths. Use dedicated environments for scGPT, scvi-tools and the Transformers-based language models. Dependencies by stage include NumPy, SciPy, pandas, PyArrow, AnnData, h5py, Scanpy, cellxgene-census, requests and scikit-learn for preparation, PyTorch and the corresponding model package for encoders, Transformers, PEFT, Accelerate, sentencepiece and model-specific quantization dependencies for chat, and umap-learn for mapping. The DOGMA evaluation uses R, Matrix and scScale. Model revisions and tokenizer settings are in the chat JSON files. Pin versions compatible with each model. The small requirements file installs only the plotting environment.

### 1. Pretraining and DOGMA evaluation

[Pretraining scripts](analysis/work/pretraining_cell_scaling/scripts/). Inputs include the 2023-05-15 Census, scTab selection and gene manifests, the historical nested sample prefixes and DOGMA reference matrices, splits and target bank. Supply local paths for those assets. The base scripts 00–04 probe, sample and download the counts and fix the 2,000-gene panel. Extension folders preserve prior samples as the bank grows. Some 3.2M and 6.4M preparation helpers were recovered from the code mirror. The direct-source builders and prefix manifests are external inputs.

With input matrices and inventories present, use the expanded scripts for 14 sizes and three seeds. Example for one scGPT checkpoint in an already provisioned compute environment:

```sh
cd "$PRE/scripts/cell_extension_12800k"
python 08_train_scgpt.py --model-index 39
python 09_embed_dogma_scgpt.py --model-index 39
```

Use `11_scvi_pipeline.py` or `12_geneformer_pipeline.py` with positional stage `train` followed by `embed` and the same index option. Run indices 0–41 for a full bank. The first 24 are seed-major over the first eight sizes. Indices 24–29 cover 444k and 888k. The last four sizes each occupy three consecutive indices. The PCA baseline uses scripts 05 and 06. The recovery variants in [retraining](analysis/storage/pretraining_rescue_20261211/retraining/) document the replacement encoder runs.

For S19A, script 14 evaluates held-out DOGMA performance. For S19B, use scripts 17, 18 and 19 in the base scripts directory. Script 18 has a per-model shell entry point. The six thinning fractions plus the full-depth 222k bank give seven depths. Set PRETRAINING_UMI_SEED for each Geneformer seed. Use the cell and UMI fit routines under [scripts/r](scripts/r/) through refit.R for the supplied point tables. The historical fit scripts remain for provenance. The current UMI refit calls scscale_effective_mi directly to evaluate the fitted parameters.

### 2. Projection, cell adapter and language model

[Experiment source](analysis/work/figure4_12800k_10k_20261211/). Prepare the frozen 8,000/5,000/10,000 train/validation/test cohort with scripts/prepare.py stages inventory, select, download, audit for seeds 0–2, and finalize. Inputs include prior donor/collection split assignments, exclusions, full-profile audits, the encoder inventory and Census data. Preserve the split and ID checks. Model assets include BioBERT, Geneformer dictionaries, the aligned checkpoint inventories, Reactome gene sets and locally available language models. Check the asset paths in the templates, including assets/legacy. The repository excludes these large or access-controlled assets.

Use scripts/setup_alignment.py --build, then setup_alignment.py, and scripts/geneformer_setup.py for Geneformer. The feature code is under encoders. The projection-head code is in each alignment/scripts/model.py and 03_train.py. The workers are scripts/alignment_worker.py and scripts/geneformer_worker.py. They require the prepared checkpoint bank and readiness receipts. A frozen encoder and frozen BioBERT provide the targets for training a cell projection. The chat stage uses 60 aligned arrays of shape 23,000 by 768, including the UMI conditions. Only the 42 cell-count conditions per pair enter Figure 4.

[Shared training](analysis/work/figure4_12800k_10k_20261211/chat/scripts/chat60.py) inserts eight learned prefix tokens per cell. The first 200 of 2,000 full updates train the adapter alone. Subsequent updates also train attention LoRA parameters. Each encoder–language model pair shares weights across sizes. Selection uses validation answer loss.

Prepare conversation files, asset inventories, checkpoint hashes, the run manifest and run directories before starting the workers. chat/scripts/prepare_chat.py, token_audit.py, chat/modern/prepare.py and chat/geneformer/prepare.py check these inputs. Historical hashes identify the original assets. Regenerate the corresponding metadata for an independent run. The two-device Llama worker expects a separate llama2 run directory with the matching identity, feature and conversation links.

```sh
cd "$F"
python chat/scripts/worker.py scgpt pilot
python chat/scripts/worker.py scgpt shared
```

For Qwen, GPT-OSS and Phi use chat/modern/worker.py with family, encoder, stage. Llama uses chat/llama2/worker.py for scVI, chat/llama2sg/worker.py for scGPT and chat/llama2gf/worker.py for Geneformer, with family argument llama. A pilot must pass before full training. A segmented run can write a checkpoint before completion. Check the training_complete field.

### 3. Original-LoRA generation and scoring

The generation design in [generation.json](analysis/generation.json) preserves the original prompt, seeds and evaluation grid. With all selected checkpoints and the prepared cohort, run `python "$ROOT/freeze_inputs.py"` once to create a new inputs.json. It checks test membership and binds local weights by hash. The historical worker uses SLURM_JOB_ID, checks device memory and validates a probe. After reviewing that probe, record the reviewed inputs.json SHA-256 in the design field of inference3/approved.json in the code tree. Keep the same design when resuming. Example within the allocated environment:

```sh
cd "$F"
python inference3/worker.py mistral-scgpt infer
```

Repeat for each pair listed in inputs.json. The worker writes 128-cell chunks with greedy complete responses. For each of panelD_accuracy and accuracy_ceiling, in that order, run collect.py then score.py from its directory under inference3. Use the supplied family mapping for the cohort. For description scores run panelC_text12/embed.py and measure.py from that directory, with all-MiniLM-L6-v2 at assets/minilm. For new projections run panelB_reference/maps.py then panelB_triptych/maps.py in their respective directories. These historical directory names predate the final lettering. Keep run-specific predictions and row identifiers outside the repository.

For new experiments, validate and stage the aggregate scores.csv, accuracy.csv and DOGMA point tables in a separate copy of data before refitting. The included examples and anonymized plot coordinates refer to the manuscript cohort. Rebuild those inputs for a new cohort. Verification against the archived numerical values is intended for the original measurements.
