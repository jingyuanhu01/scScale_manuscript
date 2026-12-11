#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(Matrix)
  library(edgeR)
  library(fgsea)
  library(data.table)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: 01_run_thinning_edgeR_fgsea.R CONFIG TASK_ID")
config <- fromJSON(normalizePath(args[[1]], mustWork = TRUE))
task_id <- as.integer(args[[2]])
if (task_id < 1L) stop("This versioned script runs thinning tasks 1..N only; task 0 is reused.")
work <- config$work_dir
output_dir <- config$output_dir

counts <- as(readMM(gzfile(file.path(work, "work", "full_pseudobulk_genes_by_samples.mtx.gz"))), "CsparseMatrix")
samples <- fread(file.path(work, "work", "full_pseudobulk_samples.csv"))
genes <- fread(file.path(work, "work", "full_pseudobulk_genes.csv"))$gene
audit <- fromJSON(file.path(work, "work", "audit.json"))
rownames(counts) <- genes
if (ncol(counts) != nrow(samples)) stop("Pseudobulk matrix/sample mismatch")

read_gene_sets <- function(path) {
  fields <- strsplit(readLines(path, warn = FALSE), "\t", fixed = TRUE)
  result <- lapply(fields, function(x) unique(x[-c(1, 2)]))
  names(result) <- vapply(fields, `[[`, character(1), 1)
  result
}
pathways <- read_gene_sets(config$gene_sets)

analyze_counts <- function(count_matrix, fraction, replicate_id) {
  result <- list()
  result_index <- 1L
  for (lineage_name in config$lineages) {
    for (stage_name in config$comparison_stages) {
      selected <- samples$lineage == lineage_name &
        samples$activation_stage %in% c(config$baseline_stage, stage_name)
      sample_sub <- copy(samples[selected])
      matrix_sub <- count_matrix[, selected, drop = FALSE]
      donor_counts <- table(sample_sub$Donor, sample_sub$activation_stage)
      if (!all(c(config$baseline_stage, stage_name) %in% colnames(donor_counts))) next
      paired <- rownames(donor_counts)[
        donor_counts[, config$baseline_stage] > 0 & donor_counts[, stage_name] > 0
      ]
      if (length(paired) < config$min_matched_donors) {
        stop(sprintf("Only %d paired donors for %s %s", length(paired), lineage_name, stage_name))
      }
      retain <- sample_sub$Donor %in% paired
      sample_sub <- sample_sub[retain]
      matrix_sub <- matrix_sub[, retain, drop = FALSE]
      sample_sub[, Donor := factor(Donor)]
      sample_sub[, condition := relevel(factor(activation_stage), ref = config$baseline_stage)]
      design <- model.matrix(~ Donor + condition, data = sample_sub)

      y <- DGEList(counts = matrix_sub)
      keep <- filterByExpr(y, design = design)
      if (!any(keep)) stop(sprintf("No expressed genes at fraction %.4g for %s %s", fraction, lineage_name, stage_name))
      y <- y[keep, , keep.lib.sizes = FALSE]
      y <- calcNormFactors(y)
      y <- estimateDisp(y, design, robust = TRUE)
      fit <- glmQLFit(y, design, robust = TRUE)
      test <- glmQLFTest(fit, coef = ncol(design))
      table <- topTags(test, n = Inf, sort.by = "none")$table
      ranking <- sign(table$logFC) * sqrt(pmax(table$F, 0))
      names(ranking) <- rownames(table)
      ranking <- sort(ranking, decreasing = TRUE)

      set.seed(config$seed + task_id * 1009L + result_index)
      fg <- fgseaMultilevel(
        pathways = pathways,
        stats = ranking,
        minSize = config$fgsea_min_size,
        maxSize = config$fgsea_max_size,
        scoreType = "std",
        eps = config$fgsea_eps
      )
      fg[, leadingEdge := vapply(leadingEdge, paste, character(1), collapse = ";")]
      fg[, `:=`(
        task_id = task_id,
        replicate = replicate_id,
        fraction = fraction,
        target_median_umi = fraction * audit$median_total_umi_per_cell,
        target_id = paste(lineage_name, stage_name, "vs", config$baseline_stage, sep = "_"),
        lineage = lineage_name,
        stage = stage_name,
        baseline_stage = config$baseline_stage,
        n_matched_donors = length(paired)
      )]
      result[[result_index]] <- fg
      result_index <- result_index + 1L
    }
  }
  rbindlist(result, use.names = TRUE, fill = TRUE)
}

set.seed(config$seed + task_id * 1000003L)
fractions <- sort(as.numeric(config$fractions), decreasing = TRUE)
current <- counts
current_fraction <- 1.0
outputs <- vector("list", length(fractions))
for (i in seq_along(fractions)) {
  fraction <- fractions[[i]]
  current@x <- as.numeric(
    rbinom(length(current@x), size = as.integer(round(current@x)), prob = fraction / current_fraction)
  )
  current <- drop0(current)
  outputs[[i]] <- analyze_counts(current, fraction, task_id)
  current_fraction <- fraction
  message(sprintf("task %d completed fraction %.4g", task_id, fraction))
}
output <- rbindlist(outputs, use.names = TRUE, fill = TRUE)

setcolorder(output, c(
  "task_id", "replicate", "fraction", "target_median_umi", "target_id", "lineage", "stage",
  "baseline_stage", "n_matched_donors", "pathway", "pval", "padj", "ES", "NES", "size", "leadingEdge"
))
out_path <- file.path(output_dir, "tasks", sprintf("task_%02d_fgsea.csv.gz", task_id))
fwrite(output, out_path)
cat(sprintf("wrote %s (%d rows)\n", out_path, nrow(output)))
