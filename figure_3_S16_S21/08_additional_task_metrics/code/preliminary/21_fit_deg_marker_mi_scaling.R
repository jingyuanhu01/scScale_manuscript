#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_file <- file.path(work, "outputs/20_deg_marker_contrast_mi/20_deg_marker_mi_points.csv")
output_dir <- file.path(work, "outputs/21_deg_marker_mi_scaling")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(input_file, check.names = FALSE)
points$U <- ave(
  points$median_hvg_umi,
  points$sampling_rate_of_heldout_pool,
  FUN = median
)
stopifnot(
  nrow(points) == 42L,
  length(unique(points$sampling_rate_of_heldout_pool)) == 14L,
  all(table(points$sampling_rate_of_heldout_pool) == 3L),
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0),
  all(points$n_marker_genes == 300L),
  all(points$n_pairwise_contrasts == 15L),
  all(points$contrast_rank == 5L)
)

fit <- scscale_effective_fit(
  data = points,
  d = 15,
  n_reference = 300,
  U_reference = max(points$U),
  U_col = "U",
  mi_col = "I_empirical",
  weighting = "inverse_variance",
  n_starts = 30L,
  seed = 20260819L,
  I_infinity_max_factor = 2
)

curve <- predict(
  fit,
  newdata = data.frame(U = seq(min(points$U), max(points$U), length.out = 500), n = 300),
  type = "all"
)
summary_points <- aggregate(I_empirical ~ U, points, function(x) c(mean = mean(x), sd = sd(x)))
summary_points <- data.frame(
  U = summary_points$U,
  I_mean = summary_points$I_empirical[, "mean"],
  I_sd = summary_points$I_empirical[, "sd"]
)
metric_summary <- aggregate(
  cbind(effect_pearson, effect_spearman) ~ U,
  points,
  function(x) c(mean = mean(x), sd = sd(x))
)
metric_summary <- data.frame(
  U = metric_summary$U,
  pearson_mean = metric_summary$effect_pearson[, "mean"],
  pearson_sd = metric_summary$effect_pearson[, "sd"],
  spearman_mean = metric_summary$effect_spearman[, "mean"],
  spearman_sd = metric_summary$effect_spearman[, "sd"]
)
parameters <- data.frame(
  parameter = names(coef(fit)), estimate = unname(coef(fit)), row.names = NULL
)
parameters$rmse <- fit$metrics$rmse
parameters$mae <- fit$metrics$mae
parameters$I_infinity_identified <- fit$I_infinity_identified
parameters$I_infinity_boundary <- fit$I_infinity_boundary
parameters$convergence <- fit$optimization$convergence

write.csv(points, file.path(output_dir, "21_deg_marker_mi_points.csv"), row.names = FALSE)
write.csv(summary_points, file.path(output_dir, "21_deg_marker_mi_summary.csv"), row.names = FALSE)
write.csv(metric_summary, file.path(output_dir, "21_deg_marker_effect_correlation_summary.csv"), row.names = FALSE)
write.csv(fit$calibration, file.path(output_dir, "21_deg_marker_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "21_deg_marker_mi_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "21_deg_marker_fit_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "21_deg_marker_effective_fit.rds"))

config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = "permutation-null-corrected empirical MI between reference and held-out marker contrast matrices",
  observations = "300 unique reference-defined marker genes",
  features = "15 signed pairwise cell-type contrasts",
  intrinsic_rank = 5,
  d = 15,
  n_reference = 300,
  n_thinning_replicates = 3,
  weighting = "inverse_variance",
  theoretical_spike_MI_used = FALSE,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "21_config.json"), pretty = TRUE, auto_unbox = TRUE)

fit_status <- if (isTRUE(fit$I_infinity_identified)) {
  sprintf("Estimated plateau = %.3f nats.", unname(coef(fit)["I_infinity"]))
} else {
  sprintf(
    "Observed depth range does not identify a plateau; I_inf reached the configured upper bound (%.3f).",
    unname(coef(fit)["I_infinity"])
  )
}

plot <- ggplot() +
  geom_ribbon(
    data = summary_points,
    aes(x = U, ymin = pmax(0, I_mean - I_sd), ymax = I_mean + I_sd),
    fill = "#FED7AA", alpha = 0.55
  ) +
  geom_line(data = curve, aes(U, I_fitted), color = "#E87521", linewidth = 1.2) +
  geom_point(data = points, aes(U, I_empirical), color = "#64748B", alpha = 0.60, size = 1.65) +
  geom_point(data = summary_points, aes(U, I_mean), color = "#0F172A", size = 2.45) +
  labs(
    title = "Marker-gene contrast information scales with RNA depth",
    subtitle = "300 reference-defined markers · 15 pairwise cell-type contrasts · intrinsic rank 5",
    x = "Median held-out UMI per cell within 2,000 HVGs",
    y = "Empirical marker-contrast information (nats)",
    caption = paste(
      "Points: three independent thinning realizations per depth, permutation-null corrected.",
      "Curve: UMI-anchored effective fit.\n", fit_status
    )
  ) +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold"),
    plot.caption = element_text(hjust = 0, size = 8.4, margin = margin(t = 8))
  )

ggsave(file.path(output_dir, "21_deg_marker_mi_scaling.png"), plot,
       width = 7.9, height = 5.4, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "21_deg_marker_mi_scaling.pdf"), plot,
       width = 7.9, height = 5.4, bg = "white")

message("Saved marker-contrast MI scaling to ", output_dir)
