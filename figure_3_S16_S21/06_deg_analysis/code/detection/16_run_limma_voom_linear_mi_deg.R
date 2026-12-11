#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Matrix)
  library(edgeR)
  library(limma)
  library(data.table)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Usage: 16_run_limma_voom_linear_mi_deg.R CONFIG MODE TASK_ID")
config <- fromJSON(normalizePath(args[[1]], mustWork = TRUE))
mode <- args[[2]]
task_id <- as.integer(args[[3]])
work <- config$work_dir
output_dir <- config$output_dir

counts <- as(
  readMM(gzfile(file.path(work, "work", "full_pseudobulk_genes_by_samples.mtx.gz"))),
  "dgCMatrix"
)
samples <- fread(file.path(work, "work", "full_pseudobulk_samples.csv"))
genes <- fread(file.path(work, "work", "full_pseudobulk_genes.csv"))$gene
audit <- fromJSON(file.path(work, "work", "audit.json"))
rownames(counts) <- genes
if (ncol(counts) != nrow(samples)) stop("Pseudobulk matrix/sample mismatch")

fit_lineage <- function(count_matrix, lineage_name) {
  stages <- c(config$baseline_stage, config$comparison_stages)
  selected <- samples$lineage == lineage_name & samples$activation_stage %in% stages
  sample_sub <- copy(samples[selected])
  matrix_sub <- count_matrix[, selected, drop = FALSE]

  donor_stage <- table(sample_sub$Donor, sample_sub$activation_stage)
  has_baseline <- donor_stage[, config$baseline_stage] > 0
  has_comparison <- rowSums(donor_stage[, config$comparison_stages, drop = FALSE] > 0) > 0
  eligible <- rownames(donor_stage)[has_baseline & has_comparison]
  retain <- sample_sub$Donor %in% eligible
  sample_sub <- sample_sub[retain]
  matrix_sub <- matrix_sub[, retain, drop = FALSE]
  sample_sub[, Donor := factor(Donor)]
  sample_sub[, activation_stage := relevel(factor(activation_stage, levels = stages), ref = config$baseline_stage)]
  design <- model.matrix(~ Donor + activation_stage, data = sample_sub)

  y <- DGEList(counts = matrix_sub)
  keep <- filterByExpr(y, design = design)
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y)
  voom_data <- voom(y, design = design, plot = FALSE)
  fit <- eBayes(lmFit(voom_data, design), robust = TRUE)

  outputs <- list()
  for (i in seq_along(config$comparison_stages)) {
    stage_name <- config$comparison_stages[[i]]
    coefficient <- match(paste0("activation_stage", stage_name), colnames(design))
    if (is.na(coefficient)) stop(sprintf("Missing coefficient for %s %s", lineage_name, stage_name))
    result <- as.data.table(
      topTable(fit, coef = coefficient, number = Inf, sort.by = "none"),
      keep.rownames = "gene"
    )
    setnames(result, c("P.Value", "adj.P.Val"), c("PValue", "FDR"))
    matched <- rownames(donor_stage)[
      donor_stage[, config$baseline_stage] > 0 & donor_stage[, stage_name] > 0
    ]
    result[, `:=`(
      target_id = paste(lineage_name, stage_name, "vs", config$baseline_stage, sep = "_"),
      lineage = lineage_name,
      stage = stage_name,
      baseline_stage = config$baseline_stage,
      n_matched_donors = length(matched)
    )]
    setcolorder(result, c(
      "target_id", "lineage", "stage", "baseline_stage", "n_matched_donors", "gene",
      "logFC", "AveExpr", "t", "PValue", "FDR", "B"
    ))
    outputs[[i]] <- result
  }
  rbindlist(outputs, use.names = TRUE)
}

analyze_all_lineages <- function(count_matrix) {
  rbindlist(
    lapply(config$lineages, function(lineage_name) fit_lineage(count_matrix, lineage_name)),
    use.names = TRUE
  )
}

if (mode == "reference") {
  reference <- analyze_all_lineages(counts)
  reference[, reference_detected := FDR < config$detection_fdr]
  fwrite(reference, file.path(output_dir, "reference", "16_full_depth_deg_statistics.csv.gz"))
  fwrite(
    reference[reference_detected == TRUE],
    file.path(output_dir, "reference", "16_full_depth_reference_degs.csv.gz")
  )
  summary <- reference[, .(
    n_genes_tested = .N,
    n_reference_degs = sum(reference_detected),
    n_up = sum(reference_detected & logFC > 0),
    n_down = sum(reference_detected & logFC < 0)
  ), by = .(target_id, lineage, stage, baseline_stage, n_matched_donors)]
  fwrite(summary, file.path(output_dir, "reference", "16_full_depth_deg_counts.csv"))
  cat(sprintf("wrote limma-voom reference: %d tested rows, %d DEGs\n", nrow(reference), sum(reference$reference_detected)))
} else if (mode == "trajectory") {
  reference <- fread(file.path(output_dir, "reference", "16_full_depth_reference_degs.csv.gz"))
  ref_fields <- reference[, .(
    target_id, gene,
    reference_lineage = lineage,
    reference_stage = stage,
    reference_baseline_stage = baseline_stage,
    reference_n_matched_donors = n_matched_donors,
    reference_logFC = logFC,
    reference_FDR = FDR
  )]
  grid <- data.table(
    grid_index = seq_along(config$target_global_mi),
    target_global_mi = as.numeric(config$target_global_mi),
    fraction = as.numeric(config$fractions)
  )
  setorder(grid, -fraction)
  if (any(grid$fraction <= 0 | grid$fraction >= 1)) stop("Fractions must be strictly between zero and one")

  task_dir <- file.path(output_dir, "tasks", sprintf("replicate_%02d", task_id))
  dir.create(task_dir, recursive = TRUE, showWarnings = FALSE)
  set.seed(config$seed + task_id * 1000003L)
  current <- counts
  current_fraction <- 1.0
  for (i in seq_len(nrow(grid))) {
    fraction <- grid$fraction[[i]]
    current@x <- as.numeric(rbinom(
      length(current@x), size = as.integer(round(current@x)), prob = fraction / current_fraction
    ))
    current <- drop0(current)
    output_path <- file.path(
      task_dir, sprintf("mi_%02d_%05.2f_deg_calls.csv.gz", grid$grid_index[[i]], grid$target_global_mi[[i]])
    )
    if (file.exists(output_path) && file.info(output_path)$size > 0) {
      message(sprintf("task %d retained existing MI %.2f", task_id, grid$target_global_mi[[i]]))
      current_fraction <- fraction
      next
    }

    tested <- analyze_all_lineages(current)
    calls <- merge(ref_fields, tested, by = c("target_id", "gene"), all.x = TRUE, sort = FALSE)
    calls[, `:=`(
      task_id = task_id,
      replicate = task_id,
      fraction = fraction,
      target_global_mi = grid$target_global_mi[[i]],
      target_median_umi = fraction * as.numeric(audit$median_total_umi_per_cell),
      tested_at_depth = !is.na(FDR),
      direction_concordant = !is.na(logFC) & sign(logFC) == sign(reference_logFC),
      detected = !is.na(FDR) & FDR < config$detection_fdr & sign(logFC) == sign(reference_logFC)
    )]
    setcolorder(calls, c(
      "task_id", "replicate", "fraction", "target_global_mi", "target_median_umi", "target_id",
      "reference_lineage", "reference_stage", "reference_baseline_stage", "gene",
      "reference_logFC", "reference_FDR", "tested_at_depth", "direction_concordant", "detected",
      "logFC", "AveExpr", "t", "PValue", "FDR", "B", "n_matched_donors", "reference_n_matched_donors"
    ))
    temporary_path <- sub("\\.gz$", ".tmp.gz", output_path)
    fwrite(calls, temporary_path)
    if (!file.rename(temporary_path, output_path)) stop(sprintf("Could not finalize %s", output_path))
    message(sprintf(
      "task %d saved MI %.2f, total UMI %.1f",
      task_id, grid$target_global_mi[[i]], fraction * as.numeric(audit$median_total_umi_per_cell)
    ))
    current_fraction <- fraction
  }
} else {
  stop(sprintf("Unknown mode: %s", mode))
}
