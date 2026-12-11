#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_file <- file.path(work, "outputs/08_clustering_task/08_cell_type_mi_points.csv")
output_dir <- file.path(work, "outputs/09_cell_type_umi_scaling")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(input_file, check.names = FALSE)
stopifnot(
  nrow(points) == 14L,
  length(unique(points$median_hvg_umi)) == 14L,
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0),
  all(points$n_cell_types == 6L),
  all(points$rna_rank == 8L),
  all(points$label_matrix_rank == 5L)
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
calibration <- fit$calibration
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

write.csv(points, file.path(output_dir, "09_cell_type_mi_points.csv"), row.names = FALSE)
write.csv(calibration, file.path(output_dir, "09_cell_type_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "09_cell_type_umi_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "09_cell_type_fit_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "09_cell_type_effective_fit.rds"))

config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = "permutation-null-corrected empirical MI between rank-8 RNA and full Cell_type matrix",
  label = "Cell_type_collapsed_from_Cell_population",
  n_labels = 6,
  rna_rank = 8,
  label_matrix_rank = 5,
  d = 2000,
  n_reference = 5868,
  n_thinning_replicates = 1,
  weighting = "equal",
  theoretical_spike_MI_used = FALSE,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "09_config.json"), pretty = TRUE, auto_unbox = TRUE)

plot <- ggplot() +
  geom_line(data = curve, aes(U, I_fitted), color = "#1D4ED8", linewidth = 1.15) +
  geom_point(data = points, aes(U, I_empirical), color = "#0F172A", size = 2.5) +
  labs(
    title = "Cell-type information scaling with RNA depth",
    subtitle = "Rank-8 RNA representation versus time-independent T-cell identity",
    x = "Median query UMI per cell within 2,000 HVGs",
    y = "Empirical cell-type information (nats)",
    caption = "Points: one thinning realization per depth, permutation-null corrected. Curve: UMI-anchored effective fit."
  ) +
  theme_classic(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))

ggsave(file.path(output_dir, "09_cell_type_umi_scaling.png"), plot,
       width = 7.8, height = 5.3, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "09_cell_type_umi_scaling.pdf"), plot,
       width = 7.8, height = 5.3, bg = "white")

message("Saved cell-type UMI scaling to ", output_dir)
