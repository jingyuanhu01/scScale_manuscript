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
