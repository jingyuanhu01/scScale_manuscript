#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: 01_panel_b_fit_four_class_mi.R <points.csv> <output_dir>")
}

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(jsonlite)
  library(scScale)
})

points_file <- args[[1]]
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(points_file, check.names = FALSE)
stopifnot(
  nrow(points) == 14L,
  length(unique(points$median_hvg_umi)) == 14L,
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0),
  all(points$n_cell_types == 4L),
  all(points$rna_rank == 8L),
  all(points$label_matrix_rank == 3L)
)
points$U <- points$median_hvg_umi

fit <- scscale_effective_fit(
  data = points,
  d = 2000,
  n_reference = 5868,
  U_reference = max(points$U),
  U_col = "U",
  mi_col = "I_empirical",
  weighting = "equal",
  n_starts = 20L,
  seed = 20260819L,
  I_infinity_max_factor = 2
)

curve <- predict(
  fit,
  newdata = data.frame(U = seq(0, max(points$U), length.out = 500), n = 5868),
  type = "all"
)
parameters <- data.frame(
  parameter = names(coef(fit)),
  estimate = unname(coef(fit)),
  row.names = NULL
)
parameters$rmse <- fit$metrics$rmse
parameters$mae <- fit$metrics$mae
parameters$I_infinity_identified <- fit$I_infinity_identified
parameters$I_infinity_boundary <- fit$I_infinity_boundary
parameters$convergence <- fit$optimization$convergence

write.csv(fit$calibration,
          file.path(output_dir, "01B_four_class_mi_calibration.csv"), row.names = FALSE)
write.csv(curve,
          file.path(output_dir, "01B_four_class_mi_curve.csv"), row.names = FALSE)
write.csv(parameters,
          file.path(output_dir, "01B_four_class_mi_fit_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "01B_four_class_mi_fit.rds"))

config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = "permutation-null-corrected empirical MI between rank-8 RNA and four-class label matrix",
  labels = c("TN", "TCM", "TEM", "Other"),
  label_matrix_rank = 3,
  d = 2000,
  n_reference = 5868,
  n_thinning_replicates = 1,
  weighting = "equal",
  theoretical_spike_MI_used = FALSE,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "01B_four_class_mi_fit_config.json"),
           pretty = TRUE, auto_unbox = TRUE)

message("Saved four-class UMI-anchored MI fit to ", output_dir)
