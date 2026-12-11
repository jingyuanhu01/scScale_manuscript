# 02 — Downsample and generate replicates

Run from the repository root. `--workspace` is a separate directory for input data and generated matrices; the commands copy the bundled source/configuration there. Add `--dry-run` to inspect a command without generating matrices.

```sh
# DOGMA: 46 seeded UMI views (9 thinning rates × 5 replicates, plus full depth)
python figure_2_S4_S15/02_downsample_replicates/run.py dogma --workspace /path/to/workspace

# COMBAT: 110 participant-mixture views, each with 10,000 cells
python figure_2_S4_S15/02_downsample_replicates/run.py combat --workspace /path/to/workspace --write-design
python figure_2_S4_S15/02_downsample_replicates/run.py combat --workspace /path/to/workspace --index 0
# Repeat indices 0–109.

# Figure 2F: 20 replicates × 5 cell counts × 5 fixed batch counts
python figure_2_S4_S15/02_downsample_replicates/run.py combat-fixed-batch --workspace /path/to/workspace --write-design
python figure_2_S4_S15/02_downsample_replicates/run.py combat-fixed-batch --workspace /path/to/workspace --index 0
# Repeat replicate indices 0–19; each writes 25 nested matrices.
```

For DOGMA cell-number scaling, the encoder is reused at full depth. Generate the fixed 5,000-cell evaluation split and 50 nested training permutations with:

```sh
Rscript figure_2_S4_S15/02_downsample_replicates/cell_replicates.R \
  figure_2_S4_S15/02_downsample_replicates/dogma_ordered_cells.txt cell_replicates.rds
```

An optional third argument supplies the method-retained cell IDs, one per line. The bundled 21,524-cell order preserves the target-paired cohort; it is not the full 21,902-cell raw bank.

COMBAT's 60 reused cell selections and Figure 2F's participant plan are bundled to reproduce the original choices exactly. See [input layout](../upstream_sources/README.md) for required raw/prepared data. No representation fitting is performed by step 02.
