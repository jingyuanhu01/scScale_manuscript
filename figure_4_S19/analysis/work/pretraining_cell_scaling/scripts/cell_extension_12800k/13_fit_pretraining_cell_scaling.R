#!/usr/bin/env Rscript

# Fit the scScale logarithmic cell law to held-out DOGMA MI versus scTab pretraining cells.

args <- commandArgs(trailingOnly = TRUE)
analysis_mode <- if (length(args)) tolower(args[[1L]]) else "scscale"
if (!analysis_mode %in% c("legacy", "scscale")) stop("analysis mode must be legacy or scscale")
methods <- c("pca", "scgpt", "geneformer", "scvi")
method_labels <- c(pca = "PCA", scgpt = "scGPT", geneformer = "Geneformer", scvi = "scVI")
method_colors <- c(pca = "#3267A8", scgpt = "#B04A86", geneformer = "#D97706", scvi = "#4F6F52")
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
target_labels <- c(ADT = "Protein (ADT)", ATAC = "Chromatin accessibility (ATAC)",
  CellType = "Cell type", Stimulation = "Stimulation")
root <- "@ROOT@/work/pretraining_cell_scaling"
suffix <- if (analysis_mode == "scscale") "_scscale" else ""
output_dir <- file.path(root, paste0("outputs/cell_extension_12800k/pretraining_cell_scaling_fits", suffix))
figure_dir <- file.path(root, paste0("figures/cell_extension_12800k/pretraining_cell_scaling_fits", suffix))
combined_figure_dir <- file.path(root,
  paste0("figures/cell_extension_12800k/pretraining_cell_scaling_fits", suffix, "_combined_by_task"))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

point_file <- function(method) file.path(root, sprintf(
  "outputs/dogma_%s_mi/%s_pretraining_mi_points.csv", method, method))
points <- if (analysis_mode == "scscale") {
  values <- read.csv(file.path(root,
    "outputs/cell_extension_12800k/scscale_heldout_pretraining/scscale_outer_pretraining_points.csv"), check.names = FALSE)
  values$source_id <- values$model_id
  values$sampling_seed <- values$pretraining_seed
  values[, c("source_id", "sampling_seed", "pretraining_cells", "target", "I_heldout",
    "x_rank", "target_rank", "cca_rank", "cca_training_cells", "evaluation_cells", "method")]
} else do.call(rbind, lapply(methods, function(method) {
    values <- read.csv(point_file(method), check.names = FALSE)
    values$source_id <- if ("model_id" %in% names(values)) values$model_id else values$basis_id
    values$method <- method
    values[, c("source_id", "sampling_seed", "pretraining_cells", "target", "I_heldout",
      "x_rank", "target_rank", "cca_rank", "cca_training_cells", "evaluation_cells", "method")]
  }))
points$target[points$target == "Cell type"] <- "CellType"
if (nrow(points) != 4L * 4L * 14L * 3L || any(!is.finite(points$I_heldout)) ||
    !setequal(unique(points$target), target_order)) stop("Invalid combined MI point bank")

expected_keys <- expand.grid(method=methods, target=target_order,
  pretraining_cells=c(2220L,4440L,8880L,17760L,35520L,71040L,142080L,222000L,444000L,888000L,1600000L,3200000L,6400000L,12800000L),
  sampling_seed=0:2, stringsAsFactors=FALSE)
key <- function(d) do.call(paste, c(d[,c("method","target","pretraining_cells","sampling_seed")], sep="|"))
if (anyDuplicated(key(points)) || !setequal(key(points),key(expected_keys))) stop("Incomplete expanded point grid")

summaries <- do.call(rbind, lapply(split(points,
  interaction(points$method, points$target, points$pretraining_cells, drop = TRUE)),
  function(block) data.frame(
    method = unique(block$method), target = unique(block$target),
    pretraining_cells = unique(block$pretraining_cells), n_seeds = nrow(block),
    mean_I_heldout = mean(block$I_heldout), sd_I_heldout = sd(block$I_heldout),
    se_I_heldout = sd(block$I_heldout) / sqrt(nrow(block))
  )))
summaries <- summaries[order(match(summaries$method, methods),
  match(summaries$target, target_order), summaries$pretraining_cells), ]

source("@ROOT@/packages/scScale/R/empirical-fit.R")
grid <- exp(seq(log(min(points$pretraining_cells)), log(max(points$pretraining_cells)), length.out=400L))
fits <- list()
for (m in methods) for (t in target_order) {
  z <- points[points$method == m & points$target == t, ]
  f <- scscale_empirical_fit(z, axis="cell", x_col="pretraining_cells", mi_col="I_heldout", weighting="equal")
  cf <- coef(f)
  y <- predict(f, grid)
  stopifnot(f$diagnostics$convergence == 0, nrow(f$calibration)==14,
            all(f$calibration$n_replicates==3), all(is.finite(y)), all(diff(y)>=0),
            isTRUE(all.equal(y, unname(cf["I_infinity"] - cf["C"]*log1p(cf["B"]/grid)))))
  fits[[paste(m,t,sep="::")]] <- list(method=m, target=t, model=f, values=y)
}
combine_cells <- function(fun) do.call(rbind, lapply(fits, function(o)
  data.frame(method=o$method, target=o$target, fun(o))))
parameters <- combine_cells(function(o) {
  f <- o$model
  data.frame(as.list(coef(f)), f$metrics, B_boundary=f$diagnostics$B_boundary, weighting=f$weighting)
})
curves <- combine_cells(function(o) data.frame(pretraining_cells=grid,I_fitted=o$values))
fits <- lapply(fits, function(entry) entry$model)
write.csv(points, file.path(output_dir, "pretraining_cell_mi_points_all_methods.csv"), row.names = FALSE)
write.csv(summaries, file.path(output_dir, "pretraining_cell_mi_summary_all_methods.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "pretraining_cell_scaling_parameters.csv"), row.names = FALSE)
write.csv(curves, file.path(output_dir, "pretraining_cell_scaling_curves.csv"), row.names = FALSE)
saveRDS(fits, file.path(output_dir, "pretraining_cell_scaling_fits.rds"))

writeLines('Updated pretraining-cell fits complete', file.path(output_dir, '_SUCCESS'))
print(parameters)
