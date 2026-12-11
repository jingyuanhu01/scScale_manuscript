# Figure 6 preprocessing trace

This is a source and provenance audit, not a rerun. The main preprocessing code is present. The work needed for a portable public pipeline is chiefly connecting historical stages and pinning their inherited inputs; the remaining unclosed provenance links are listed below.

## Dependency map

```mermaid

flowchart TD

  Tahoe[Public Tahoe metadata and counts] --> Genes[Frozen 1977-gene axis]

  Tahoe --> Extract[UID-based raw extraction]

  Genes --> Extract

  Tahoe --> Chem[Morgan fingerprints and fixed SVD32]

  Extract --> Legacy[Original sampled 20x20 panel]

  Legacy --> Controls[UID-aligned controls and frozen SE600M]

  Extract --> Full[Full150 cache and protected evaluations]

  Legacy --> Nested[Native 20 to 40 to 60 to 80-drug pools]

  Full --> Nested

  Nested --> Universe[306753-cell pilot universe]

  Universe --> Calibration[12 calibration burn-ins and384 trajectories]

  Universe --> Half[153338-cell main pilot split]

  Nested --> Menu[44x94 menu and new pools]

  Half --> Menu

  Menu --> Split[Identity holdout and2545 eligible pools]

  Controls --> Split

  Chem --> Split

  Split --> References[4136-pair evaluation references]

  Split --> Online[Shared4000 prefix plus496000 selected cells]

  Calibration --> Online

  Half --> Online

```

## Step-by-step evidence

The source snapshots preserve original code and paths. They are **not standalone portable entry points**; some contain training or scheduler-related functions. No snapshot was executed during this trace. Links below identify the source lines supporting each recipe. `STEPS.json` contains the same dependency graph and exact evidence text.

### Public Tahoe metadata and condition dictionary

Public sample, drug, cell-line and full-QC observation metadata are joined into the source condition dictionary.

**Inputs:** pinned Tahoe metadata and expression shards. **Outputs:** drug dictionary, sample lookup, condition counts.

**Status:** source recovered; no rebuild executed. Evidence: [prepare.py:10](sources/jingyuan/tahoe_full_panel_20drug_10line_20261026/prepare.py#L10); [prepare.py:16](sources/jingyuan/tahoe_full_panel_20drug_10line_20261026/prepare.py#L16).

### Frozen 1,977-gene axis

Minimum detection >=4 cells in every 80-cell feasibility group; exclude MT-, RPL, RPS. The saved policy says 108 groups including both plates and off-cross groups.

**Inputs:** shared_gene_audit/gene_detection_summary.csv. **Outputs:** genes.csv ordered by token_id.

**Status:** selection code and frozen list located; upstream detection-summary generator not located. Evidence: [pipeline.py:24](sources/jingyuan/tahoe_pilot_20261022/pilot_covariance_1977/pipeline.py#L24); [pipeline.py:41](sources/jingyuan/tahoe_pilot_20261022/pilot_covariance_1977/pipeline.py#L41).

### Native count extraction

UID=plate|sample|BARCODE_SUB_LIB_ID|cell_line. Drop leading token 1/expression -2. Check full UMI against tscp_count; map token IDs to fixed gene columns and restore group_cell_index order.

**Inputs:** selected cell UIDs, token axis, pinned raw shards. **Outputs:** CSR integer counts and cell metadata.

**Status:** source recovered; no rebuild executed. Evidence: [pipeline.py:44](sources/jingyuan/tahoe_pilot_20261022/pilot_covariance_1977/pipeline.py#L44); [pipeline.py:59](sources/jingyuan/tahoe_pilot_20261022/pilot_covariance_1977/pipeline.py#L59).

### Original 20x20 sampled panel

Sample 1,000 cells/group from UID-sorted metadata with pandas random_state=20261025; binomial seed=20261025+group_id, target depth 1,000; normalize over the gene panel to 10,000 and log1p.

**Inputs:** full-QC plate6/plate14 metadata and native counts. **Outputs:** 1,000-cell samples, normalized groups, held-out source rows.

**Status:** source recovered; no rebuild executed. Evidence: [prepare.py:11](sources/jingyuan/tahoe_pilot_20261022/expanded_20x20_20261025/prepare.py#L11); [encode.py:10](sources/jingyuan/tahoe_pilot_20261022/expanded_20x20_20261025/encode.py#L10); [prepare.py:31](sources/jingyuan/tahoe_STATE_matched_stratified_20261027/prepare.py#L31).

### Shared chemical features

RDKit Morgan radius2/2048 bits; TruncatedSVD(32,random_state=20261027) over valid drug metadata in its original order; unit normalization. Four preserved basis files have identical SHA-256.

**Inputs:** drug_metadata canonical_smiles. **Outputs:** chemical_svd.npy and normalized 32D drug features.

**Status:** source recovered; no rebuild executed. Evidence: [prepare.py:31](sources/jingyuan/tahoe_small_STATE_6x6_20x20_20261027/prepare.py#L31); [prepare.py:25](sources/jingyuan/tahoe_small_STATE_6x6_20x20_20261027/prepare.py#L25).

### Control expression and frozen SE features

Original 20-line control rows inherit the frozen SE order; align expression by the same UIDs, taking first750. Added lines reuse full150 cache. SE input is native full transcriptome, distinct from the 1,977-gene target. Final audit proves exact expression-row matching.

**Inputs:** selected control UIDs, native full-transcriptome controls, SE-600M assets. **Outputs:** 750 expression and 2048D SE control rows/line.

**Status:** source recovered; no rebuild executed. Evidence: [prepare.py:46](sources/sijiazhu/tahoe_STATE_SE600M_20x10_20261026/prepare.py#L46); [raw_controls.py:1](sources/sijiazhu/tahoe_STATE_SE600M_20x10_20261026/raw_controls.py#L1); [align_controls.py:5](sources/jingyuan/tahoe_STATE_matched_stratified_20261027/align_controls.py#L5); [prepare_restart.py:28](sources/jingyuan/identity_holdout_restart_20261122/prepare_restart.py#L28).

### Full150 cache and protected evaluations

prepare_metadata_v3 enforces selected sample and single-agent 5uM. Existing bank evaluation cells are protected. Target thinning uses a SHA256-derived per-UID PANEL_UID_THIN seed. pack.py joins by row/storage_index; cached native SE embeddings can be reused by exact UID.

**Inputs:** bank-selected cells, dose-correct metadata, SE assets. **Outputs:** cache metadata/uids/Y/Z and protected evaluation UIDs.

**Status:** sources and compatible dose-correct receipt recovered; executed script version not independently hash-bound. Evidence: [prepare_metadata_v3.py:10](sources/scratch_jingyuan/tahoe_STATE_full_150x5_20261028/prepare_metadata_v3.py#L10); [extract.py:24](sources/scratch_jingyuan/tahoe_STATE_full_150x5_20261028/extract.py#L24); [pack.py:22](sources/jingyuan/tahoe_STATE_full_150x5_20261028/code/pack.py#L22).

### Native pools: 20 to 40 to 60 to 80 drugs

Expand while preserving old arrays. Add drugs using max-min Morgan Tanimoto distance with alphabetical ties. For new40/60/80 pools: thinning seed202611010000+pair_id; residual-row order202611020000+pair_id; separate250 evaluation and250 reserve. Earlier20-pair rates use the original sampled-group UMI median.

**Inputs:** public raw counts, existing protected UIDs and control arrays. **Outputs:** normalized pools, orders, fixed evaluation/development lists.

**Status:** source recovered; no rebuild executed. Evidence: [build_expansion.py:31](sources/sijiazhu/tahoe_JY3_adoption_20261102_v1/build_expansion.py#L31); [prepare.py:77](sources/sijiazhu/tahoe_JY3_large40x20_20261102_v1/prepare.py#L77); [prepare.py:180](sources/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1/prepare.py#L180); [prepare_source.py:125](sources/jingyuan/acquisition_20x80_seed0_20261117/prepare_source.py#L125).

### Reconstruct the full 4x36 pilot universe

Recover former reserve cells as well as training cells, exclude fixed evaluation. Reapply original pair-specific thinning seed202611010000+j; for j<400 use the original sampled-group median, otherwise full extracted-group median. Assert old training rows match bitwise.

**Inputs:** 144 fixed pilot IDs from pilot-coverage PLAN; source raw counts and orders. **Outputs:** 144 UID-sorted arrays containing306753 cells.

**Status:** source recovered; no rebuild executed. Evidence: [step03_prepare_cells.py:20](sources/calibration_archive/03_execution/step03_prepare_cells.py#L20); [step03_prepare_cells.py:21](sources/calibration_archive/03_execution/step03_prepare_cells.py#L21); [prepare.py:26](sources/sijiazhu/tahoe_JY3_pilot_coverage_20261102_v1/prepare.py#L26).

### Acquisition-law calibration design

MASTER_SEED2026111202; six line pairs each receive two complementary18-drug halves. Original groups use100-cell increments. Separate plate14 old-old replicates supply held-out acquisition cells. Later expansion adds8random+2old-old branches per burn-in. These are calibration runs, not the153338-cell main predictor pilot.

**Inputs:** full pilot universe and public plate14 replicate cells. **Outputs:** 12 burn-ins; original240 +24 old-old +120 appended trajectories =384.

**Status:** source recovered; no rebuild executed. Evidence: [step02_prepare_design.py:18](sources/calibration_archive/02_simulation_design/step02_prepare_design.py#L18); [prepare.py:8](sources/calibration_archive/16_old_old_replicate/prepare.py#L8); [prepare.py:17](sources/calibration_archive/04_trajectory_expansion/prepare.py#L17).

### Main predictor pilot split

Per legacy pair: default_rng(20261117+pair_id).permutation(N), first floor(N/2) to pilot, remainder to acquisition. Concatenate in pilot ID order; record original source rows and UIDs. Controls and chemistry shared across PRnet/STATE.

**Inputs:** 306753 UID-sorted pilot-universe cells. **Outputs:** 153338 pilot-training cells; complementary acquisition cells.

**Status:** source recovered; no rebuild executed. Evidence: [prepare.py:15](sources/jingyuan/pilot_half_prnet_state_20261117/prepare.py#L15); [prepare.py:22](sources/jingyuan/pilot_half_prnet_state_20261117/prepare.py#L22).

### 44-line x94-drug menu and new pools

Retain legacy splits. For new eligible pairs shuffle UID-sorted metadata with SeedSequence([20261120,pair_id]); preserve optional earlier protected250 UIDs when present, then choose evaluation250/development250. New native arrays use thinning202611200000+pair_id and fixed candidate orders.

**Inputs:** public metadata, legacy pools, optionally prior held-out UIDs. **Outputs:** 4136-condition menu, candidate/evaluation/development ledgers and new arrays.

**Status:** source recovered; no rebuild executed. Evidence: [generate_batches.py:38](sources/jingyuan/structured_batches_pilot_20261120/generate_batches.py#L38); [generate_batches.py:42](sources/jingyuan/structured_batches_pilot_20261120/generate_batches.py#L42); [prepare.py:59](sources/jingyuan/acquisition_structured_pilot_seed0_20261120/prepare.py#L59).

### Final manuscript identity split

Hash-rank IDs using 20261122|identity-restart-v1. Hold out lines and parent compounds outside pilot identities; preserve original references and append low-count-pair evaluations. Fixed common prefix is4000, policy budget496000.

**Inputs:** full menu, pilot identities, canonical parent drug structures. **Outputs:** 2545 eligible pools and identity holdout/evaluation ledgers.

**Status:** source recovered; no rebuild executed. Evidence: [audit.py:13](sources/jingyuan/identity_holdout_restart_20261122/audit.py#L13); [audit.py:66](sources/jingyuan/identity_holdout_restart_20261122/audit.py#L66).

### Final evaluation and independent control references

Reuse earlier evaluated pairs; extract low-count pairs. New control selection seed2026112200+line_index; thinning seed202611200000+group_id. New controls exclude original training-control UIDs.

**Inputs:** earlier heldout_250.npy; low-count native treated cells; disjoint public controls. **Outputs:** truth_stats.npz; reference_control_stats.npz.

**Status:** source recovered; no rebuild executed. Evidence: [prepare_restart.py:43](sources/jingyuan/identity_holdout_restart_20261122/prepare_restart.py#L43); [prepare_restart.py:60](sources/jingyuan/identity_holdout_restart_20261122/prepare_restart.py#L60); [prepare_restart.py:45](sources/jingyuan/identity_holdout_restart_20261122/prepare_restart.py#L45).

### Per-run acquisition order

Preserve common-prefix rows and permute each remaining pool with SeedSequence([20261122,seed,pair_id]). This is separate from upstream normalization/split seeds.

**Inputs:** frozen pools, initial pilot, policy features and shared prefix. **Outputs:** seed-specific tail orders, same shared prefix.

**Status:** source recovered; no rebuild executed. Evidence: [runtime.py:40](sources/jingyuan/identity_holdout_restart_20261122/runtime.py#L40).

## Important reconstruction details

- The gene panel is a frozen feasibility-derived panel, not a strictly prospective pilot-only gene selection. Reusing its saved ordered tokens is different from repeating the original feasibility audit.
- Do not apply one normalization seed across all pools. Legacy sampled groups, native expanded groups, per-UID full-cache targets, and final low-count references use different seeds. Some rates use the median of an earlier 1,000-cell sample rather than the full available population.
- Do not drop former calibration/development reserves when constructing the306753-cell pilot universe. Its preparation deliberately restored them before the later50/50 split.
- Calibration also uses plate14 replicate cells for old-old branches; the main acquisition/evaluation panel is based on plate6. A downloader restricted to plate6 would not reconstruct calibration.
- Expression targets use panel-normalized log1p counts. The frozen SE encoder consumes native full-transcriptome control counts, not these thinned targets.
- Original controls are matched by UID and row order. The final reference controls are separately sampled and disjoint.
- Matching the protocol and seeds does not establish bitwise equality across different NumPy/pandas/RDKit/scikit-learn/PyTorch versions. No rebuild or training was performed to test equality.

## What is preserved

`SOURCE_MANIFEST.json` binds original paths (or tar members), snapshot paths, byte sizes and SHA-256. `BASIS_LINEAGE_CHECK.json` records the four matching chemical bases. `PILOT_SOURCE_PATHS.json` records the144 existing pilot source arrays without copying their contents. Historical receipts are explicitly stored under `receipts/`; they are not newly rerun validations. New static validation is `TRACE_VALIDATION.json`.

The complete trace is also saved under `/n/lab_storage/rongma_lab/Lab/jingyuan/figure6_shared4k_20261211/preprocessing_trace/`. No raw counts, cell UID ledgers, embeddings or model weights are added to Git.

## Remaining open items

See [OPEN_ITEMS.md](OPEN_ITEMS.md). Source recovery alone is not evidence that a clean public-data rebuild already works.
