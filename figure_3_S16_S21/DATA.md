# Data and full-analysis prerequisites

The final renderer needs only the bundled plotting tables. Full raw-data recomputation is separate and was not retested during this cleanup.

The source data are the Trynka lab T-cell activation resource: counts and cell/gene metadata at `https://trynkalab.cog.sanger.ac.uk/3obj/`, plus five annotated H5AD views at `https://trynkalab.cog.sanger.ac.uk/`. Exact filenames are in stage 01's original download scripts. Availability was not rechecked and no raw data were downloaded.

The original analysis layout expects:

- Selected-cohort and 2,000-HVG matrices in `jingyuan/figure3_tcell_mi_validation/outputs/`, plus their copies/references under `jingyuan/figure3_final_audit/*/inputs/`.
- Molecular views and task representations under `figure3_final_audit/01_information_scaling/results/01_native_pipeline/`.
- Snapshot matrices, reference definitions and intermediate 16h inputs under `figure3_final_audit/02_mi_level_task_grid/`.
- Gene/cell metadata and sparse 16h count triples under `jingyuan/tcell_gene_embedding/input/`.
- Full pseudobulk counts under `jingyuan/tcell_pathway_pilot/work/`, and the original Hallmark gene-set file at the path in its configs.
- scVI inputs, trained models and per-model outputs under `jingyuan/figure3_scvi/` for a full companion rerun.

These inputs and their large intermediate results are not bundled. `scripts/prepare_analysis.py` restores source files and configs only; it does not supply missing scientific inputs or constitute a new end-to-end orchestration layer. The original shared preparation sources and retained source paths make the data contracts inspectable. Keep the distinct main-panel, 16h separation, balanced-network and full-cohort pseudobulk cohorts separate.

The analysis order is: download/prepare, molecular views, native clustering/trajectory/network representations, scaling fits, snapshots and task metrics, DEG/pathway analysis, then scVI companion. Stage numbers organize methods rather than imposing an independent linear execution order. A full rerun needs Python scientific packages (including scanpy, scikit-learn and scvi-tools), R/scScale, edgeR, limma, fgsea, WGCNA and the original trajectory dependencies. The three packages in `requirements.txt` cover the fast renderer only.

The compact exporter reads completed analyses. It evaluates the original density-display curves and fixed-seed KMeans display centres for S21 once; it neither trains scVI nor re-estimates scaling fits. Normal rendering simply reads these exported values. The full scVI code retains the original legacy-information estimator and its rank caveat; do not replace it silently with the full-rank diagnostic.

## Pretrained scGPT inputs

Stage 10 reuses the prepared T-cell views and original task references from stage 09. It uses the official human pretrained checkpoint (`args.json`, `vocab.json`, `best_model.pt`) and scGPT inference source; these are not uploaded. See [the official scGPT repository](https://github.com/bowang-lab/scGPT) for code and checkpoint access. The exact checkpoint hash and gene coverage are in [SCGPT_PROVENANCE.json](SCGPT_PROVENANCE.json).

The full-analysis files `10_scgpt_00_prepare.py` through `10_scgpt_07_plot.py` prepare matched views, perform frozen inference, compute task features and recovery metrics, fit information curves, export nine tables, validate, and render. `10_scgpt_09_contract.R` checks the pinned historical scScale estimator against original saved values. Batch wrappers record the lab environments and dependencies. Adapt those paths for another system; the scGPT source, checkpoint, legacy scScale source checkout, prepared matrices, and original scVI/reference outputs remain prerequisites. No scGPT training or fine-tuning is performed. The compact-data render command requires none of these large inputs.

## BBP analysis prerequisites (stage 11)

The compact BBP renderer is self-contained. Full recomputation uses the original 5,868-cell, 2,000-HVG count matrix and accompanying cell/gene metadata under `jingyuan/figure3_final_audit/02_mi_level_task_grid/inputs/`. The accepted count matrix SHA-256 is `b31b2855904e99e937336caa4e1f25277ec495b54b7c7c33444cc2bf66ec8549`.

Restore the source layout with `scripts/prepare_analysis.py` before adapting/running these historical scripts. The calculation order is: original spectrum (`tcell_scscale_fit_audit_20261029`); dense depth spectra and MP fits (`tcell_smoothed_mp_edge_20261029`); smoothed MP edge and the five target-400 spectra (`tcell_conservative_mp_edge_20261105`, including `clean_400`); gap calibration, smoothing and leave-out calculations (`tcell_gap_cutoff_20261105`); monotone rank detection (`tcell_gap_emergence_20261105`); ordered conditional information and smoothing (`tcell_pc16_32_information_20261105`, `tcell_smooth_information_selected_20261105`); loading-gene enrichment (`tcell_spikes_16_32_biology_20261105`, `tcell_all32_heatmaps_20261105`); and final assembly (`tcell_supplementary_figure_20261105/revision2`). The earlier RMT, spike-information and rank-50–70 scripts also provide imported helper functions. Create their historical output directories before running scripts that assume them.

Enrichment requires the archived `jingyuan/pbmc_flex_information_scaling/input/pathways/MSigDB_Hallmark_2020.txt` and `jingyuan/tcell_spikes_16_32_biology_20261105/reference/ReactomePathways.gmt`, together with full-gene counts and marker metadata for the historical biological annotations. These reference files and raw matrices are not bundled. The complete 625-by-32 enrichment result and all per-matrix PC information estimates are retained in `data/11_*`.

Historical MP fitting uses the scScale 0.0.5 API (`scscale_fit` and associated spectrum helpers); current scScale versions are not assumed drop-in replacements. Python calculations additionally use SciPy, scikit-learn, and the dependencies imported in each original script. Full recomputation was not rerun during packaging. The fast path only needs `requirements.txt`.
