#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_file <- file.path(work, "outputs/11_tcm_temra_classification/11_tcm_temra_points.csv")
output_dir <- file.path(work, "outputs/12_tcm_temra_mi_scaling")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
points <- read.csv(input_file, check.names = FALSE)
stopifnot(
  nrow(points) == 14L,
  length(unique(points$median_hvg_umi)) == 14L,
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0),
  all(points$n_cells == 1499L),
  all(points$n_tcm == 1443L),
  all(points$n_temra == 56L),
  all(points$rna_rank == 8L),
  all(points$label_matrix_rank == 1L)
)
points$U <- points$median_hvg_umi

fit <- scscale_effective_fit(
  data = points, d = 2000, n_reference = 1499,
  U_reference = max(points$U), U_col = "U", mi_col = "I_empirical",
  weighting = "equal", n_starts = 20L, seed = 20260819L,
  I_infinity_max_factor = 2
)
curve <- predict(
  fit, newdata = data.frame(U = seq(0, max(points$U), length.out = 500), n = 1499),
  type = "all"
)
parameters <- data.frame(parameter = names(coef(fit)), estimate = unname(coef(fit)),
                         row.names = NULL)
parameters$rmse <- fit$metrics$rmse
parameters$mae <- fit$metrics$mae
parameters$I_infinity_identified <- fit$I_infinity_identified
parameters$I_infinity_boundary <- fit$I_infinity_boundary
parameters$convergence <- fit$optimization$convergence
write.csv(points, file.path(output_dir, "12_tcm_temra_mi_points.csv"), row.names = FALSE)
write.csv(fit$calibration, file.path(output_dir, "12_tcm_temra_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "12_tcm_temra_mi_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "12_tcm_temra_fit_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "12_tcm_temra_effective_fit.rds"))
config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = "permutation-null-corrected empirical MI between rank-8 RNA and binary TCM/TEMRA labels",
  selected_cells = "TCM and TEMRA only", n_labels = 2, rna_rank = 8,
  label_matrix_rank = 1, d = 2000, n_reference = 1499,
  n_thinning_replicates = 1, weighting = "equal",
  theoretical_spike_MI_used = FALSE,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "12_config.json"), pretty = TRUE, auto_unbox = TRUE)
fit_status <- if (isTRUE(fit$I_infinity_identified)) {
  sprintf("Estimated plateau I_inf = %.3f.", unname(coef(fit)["I_infinity"]))
} else {
  sprintf(
    "Observed depth range does not identify a plateau; I_inf reached the configured upper bound (%.3f).",
    unname(coef(fit)["I_infinity"])
  )
}
plot <- ggplot() +
  geom_line(data = curve, aes(U, I_fitted), color = "#7656A5", linewidth = 1.15) +
  geom_point(data = points, aes(U, I_empirical), color = "#0F172A", size = 2.5) +
  labs(
    title = "TCM–TEMRA label-information scaling with RNA depth",
    subtitle = "Rank-8 RNA representation versus binary identity in 1,499 selected cells",
    x = "Median query UMI per selected cell within 2,000 HVGs",
    y = "Empirical TCM–TEMRA label information (nats)",
    caption = paste(
      "Points: one thinning realization per depth, permutation-null corrected. Curve: UMI-anchored effective fit.\n",
      fit_status
    )
  ) +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold"),
    plot.caption = element_text(hjust = 0, size = 8.5, margin = margin(t = 8))
  )
ggsave(file.path(output_dir, "12_tcm_temra_mi_scaling.png"), plot,
       width = 7.8, height = 5.3, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "12_tcm_temra_mi_scaling.pdf"), plot,
       width = 7.8, height = 5.3, bg = "white")
message("Saved TCM–TEMRA MI scaling to ", output_dir)
