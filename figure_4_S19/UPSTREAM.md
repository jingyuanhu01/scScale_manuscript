# Rebuilding Figure 4 and supplements

For a CPU replay of the published figures and fits, use [README](README.md). The following stages rebuild measurements in a **new** run directory. They never submit jobs. The driver prints commands unless you append `--run`. Use normal Python with assertions enabled. Keep the same absolute run path throughout.

```sh
# From figure_4_S19 in a full manuscript checkout
ROOT=/absolute/path/to/new_run
python materialize.py "$ROOT"
P="$ROOT/pipeline.py"
python "$P" --help
python "$P" train mistral-scgpt    # preview only
```

## External inputs and environments

- Use Python 3.10 and separate environments. [Environment pins](environments.md) list key versions from the experiment. Activate the appropriate environment before each stage. The depth scripts invoke `python` from PATH.
- S19 uses the deposited [GSE166188](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE166188) DIG control and stimulated count matrices. `dogma.py` streams the GEO archive, keeps 12 files and checks their hashes. Offline runs can put these [exact files](analysis/dogma/files.json) under `$ROOT/work/dogma_seq/data/processed/`. Supply the original cluster assignments or labels in a CSV indexed by cell. The [shared Figure 2 annotation helper](../figure_2_S4_S15/README.md#dogma-cell-types-shared-with-figure-s19) checks the cluster identities and builds the same CellType target for S19. The original metadata.csv.gz has SHA-256 `b153d9b839372925e7c1684881ba13f3cab56b0999d86e5b45c998fb24285994`. These annotations are not contained in the GEO matrices. Stimulation comes from the sample. Reproducing these targets uses the original annotation decisions.
- Use the scScale revision below for held-out evaluation. Later versions removed functions used here. The compact figure refit has its own bundled functions.
- Allow access to Census 2023-05-15, GitHub and Hugging Face. Obtain model access including Llama and set HF_TOKEN privately if needed. The asset scripts use the original model revisions and verify the Geneformer 30M dictionaries by hash before use. Chat preparation checks Reactome against SHA-256 `8c1dbc8578431da5d2d5118262718c60b553a9be3398e93658daa069e4a9afd4`. If the current download has changed, supply that exact ReactomePathways.gmt.zip under `$ROOT/storage/figure4_12800k_10k_20261211/chat/assets/`.

## 1. Prepare the data before training

Run from this directory after materializing the run. The first command previews every preparation step. The second downloads counts and prepares the data without training or model weights. It needs the counts environment and huggingface-hub for the two Geneformer dictionaries.

```sh
python "$P" prepare
python "$P" prepare --run
```

| Input or output | How it is constructed |
|---|---|
| Eligible cells | CELLxGENE Census 2023-05-15, raw human RNA counts, scTab filters and the May 2023 Cell Ontology. The pinned filter selects 22,190,622 cells. |
| Pretraining | Three independently sampled orders. Each seed uses the first n rows at 2,220, 4,440, 8,880, 17,760, 35,520, 71,040, 142,080, 222,000, 444,000, 888,000, 1.6M, 3.2M, 6.4M and 12.8M. Seeds may overlap. |
| Genes and depth | Select 2,000 highly variable genes from the 222,000-cell seed 0 sample. Thin counts at 2.5%, 5%, 10%, 20%, 40% and 70% with a full-depth baseline for each seed. |
| Downstream | Exclude the union of 20,509,402 pretraining IDs. Preserve collection–donor assignments, exclude prior pilot cells and prioritize the prior evaluation subset. Audit 69,000 candidates for duplicates and exact profile overlap. |
| Splits | 8,000 train, 5,000 validation, 10,000 test. Collection–donor groups cannot cross downstream splits. Pretraining excludes the downstream cells but may include other cells from the same donors. |

The run stores ordered pretraining IDs in `work/pretraining_cell_scaling/manifests/nested/`, count matrices in `work/pretraining_cell_scaling/data/nested_raw/` and zero-based row lists in `storage/figure4_12800k_10k_20261211/data/cohort/split_indices.json`. Each list indexes the same cohort matrix. ID order, gene order, split membership and profile checks must pass. Individual stages are `counts 0`, `counts 1`, `counts 2`, `panel` and `cohort`, in that order.

## 2. DOGMA and pretraining

```sh
git clone https://github.com/ChesleaZ/scScale.git "$ROOT/packages/scScale"
git -C "$ROOT/packages/scScale" checkout 599b6101be9807132b8ef5e1769ad8de7ec4b4aa
python dogma.py "$ROOT" --metadata /path/to/metadata.csv.gz
python "$P" assets --run
```

The DOGMA builder uses the Figure 2 order of 21,524 cells to subset GEO RNA counts, regenerates the 5,000-cell evaluation split and builds the ATAC, cell type and stimulation targets. The R evaluators read the matched protein counts directly. Counts downloads are large. Keep the chunk cache until all 14 nested sizes are validated. The [sampling recipe](analysis/sampling.json) binds the eligible Census order, three 12.8M sequences, ordered gene panel, held-out pool and cohort by digest. The split string indexes sorted collection–donor groups in the remaining pool (0 train, 1 validation, 2 test, dash excluded). Exclusions and priority entries are zero-based positions in that pool before group filtering.

For each of `pca`, `scgpt`, `scvi` and `geneformer`, set M and run both stages in its environment. Use a high-memory host for large inputs. The 42 count conditions use the 12.8M extension workers for every size. Each encoder adds 18 depth conditions. Interrupted training must finish before embedding. Rerun the same stage after a segment ends.

```sh
M=scgpt
python "$P" pretrain "$M" --run
python "$P" depth "$M" --run
# Once all four methods are complete
python "$P" dogma-score --run
```

## 3. Projection, adapter and LoRA

```sh
python "$P" build --run
python "$P" align scgpt --run
python "$P" align scvi --run
python "$P" align geneformer --run
python "$P" chat-data --run
python "$P" modern --run
python "$P" geneformer-chat --run
```

The inventory hashes the 126 cell-count and 54 depth checkpoints. Selection excludes all pretraining IDs and audits exact expression profiles across all seeds. The frozen split is 8,000/5,000/10,000. Alignment trains projection heads and verifies 60 arrays per encoder. Geneformer reuses the scGPT branch's frozen text targets.

Run `python "$P" train PAIR --run` for every combination of mistral, qwen, gpt-oss, phi and llama2 with scgpt, scvi and geneformer. Use names such as `gpt-oss-scvi`. The historical llama2 key denotes the two-device **Llama 4 Scout** worker. A pilot grounding check gates shared training. Updates 1–200 train the eight-token adapter alone. The remaining 1,800 updates also train rank-8 attention LoRA. Resume incomplete segments with the same command. Selection uses validation loss.

## 4. Generation, scoring and figures

```sh
python "$P" freeze --run
python "$P" generate mistral-scgpt --run
```

Freeze once after all 15 pairs finish. Each inference process expects SLURM_JOB_ID and an existing allocation. It writes a validation probe to `$ROOT/storage/figure4_12800k_10k_20261211/inference3/PAIR/`. Inspect that probe before recording `{"design":"SHA256_OF_INPUTS_JSON"}` in `$ROOT/work/figure4_12800k_10k_20261211/inference3/approved.json`. Use the digest printed by freeze. The worker waits 12 minutes and can be resumed. Repeat generate for every pair. Each uses the same ordered 10,000 cells and 42 count conditions.

```sh
python "$P" score --run
python export.py "$ROOT" "$ROOT/results"
```

Export builds new Figure 4, S19 and S20 directories, refits the curves and checks the S20 confusion counts against accuracy. It preserves the schematic artwork and historical S20 Cell2Sentence panels. Examples use the two original test positions and stop if a response cannot be parsed. No model predictions are substituted from the published tables.

**Validation scope.** CPU checks used saved lab inputs for sampling, cohort assembly, conversations, scoring and export. The public download and full training sequence have not been rerun end to end. Newly trained weights can differ from the historical mixture of original and recovered checkpoints. Use a fresh run for changed inputs.
