#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_file <- file.path(
  work, "outputs/24_published_pseudotime_task/24_published_pseudotime_mi_points.csv"
)
output_dir <- file.path(work, "outputs/25_published_pseudotime_mi_scaling")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(input_file, check.names = FALSE)
points$U <- ave(
  points$median_hvg_umi,
  points$sampling_rate_of_query_pool,
  FUN = median
)
stopifnot(
  nrow(points) == 42L,
  length(unique(points$sampling_rate_of_query_pool)) == 14L,
  all(table(points$sampling_rate_of_query_pool) == 3L),
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0),
  all(points$rna_rank == 8L),
  all(points$task_spline_df == 6L),
  all(points$task_matrix_rank == 5L)
)

fit <- scscale_effective_fit(
  data = points,
  d = 2000,
  n_reference = 5868,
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
  newdata = data.frame(
    U = seq(min(points$U), max(points$U), length.out = 500), n = 5868
  ),
  type = "all"
)
summary_points <- aggregate(I_empirical ~ U, points, function(x) {
  c(mean = mean(x), sd = sd(x), min = min(x), max = max(x))
})
summary_points <- data.frame(
  U = summary_points$U,
  I_mean = summary_points$I_empirical[, "mean"],
  I_sd = summary_points$I_empirical[, "sd"],
  I_min = summary_points$I_empirical[, "min"],
  I_max = summary_points$I_empirical[, "max"]
)
parameters <- data.frame(
  parameter = names(coef(fit)), estimate = unname(coef(fit)), row.names = NULL
)
parameters$rmse <- fit$metrics$rmse
parameters$mae <- fit$metrics$mae
parameters$I_infinity_identified <- fit$I_infinity_identified
parameters$I_infinity_boundary <- fit$I_infinity_boundary
parameters$convergence <- fit$optimization$convergence

write.csv(points, file.path(output_dir, "25_published_pseudotime_mi_points.csv"), row.names = FALSE)
write.csv(summary_points, file.path(output_dir, "25_published_pseudotime_mi_summary.csv"), row.names = FALSE)
write.csv(fit$calibration, file.path(output_dir, "25_published_pseudotime_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "25_published_pseudotime_mi_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "25_published_pseudotime_fit_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "25_published_pseudotime_effective_fit.rds"))

config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = paste(
    "permutation-null-corrected empirical MI between rank-8 RNA and",
    "a rank-5 natural cubic spline basis of published activation pseudotime"
  ),
  target = "published Activation_pseudotime; never re-estimated after thinning",
  rna_rank = 8,
  task_spline_df = 6,
  task_matrix_rank = 5,
  d = 2000,
  n_reference = 5868,
  n_thinning_replicates = 3,
  weighting = "inverse_variance",
  theoretical_spike_MI_used = FALSE,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "25_config.json"), pretty = TRUE, auto_unbox = TRUE)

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
    aes(x = U, ymin = I_min, ymax = I_max),
    fill = "#DBEAFE", alpha = 0.70
  ) +
  geom_line(data = curve, aes(U, I_fitted), color = "#2563EB", linewidth = 1.2) +
  geom_point(data = points, aes(U, I_empirical), color = "#64748B", alpha = 0.55, size = 1.65) +
  geom_point(data = summary_points, aes(U, I_mean), color = "#0F172A", size = 2.45) +
  scale_x_continuous(limits = c(0, 455), expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.07))) +
  labs(
    title = "Published activation-pseudotime information across RNA depth",
    subtitle = "Rank-8 RNA versus a frozen rank-5 smooth basis of published pseudotime",
    x = "Median query UMI per cell within 2,000 HVGs",
    y = "Empirical pseudotime information (nats)",
    caption = paste(
      "Points: three thinning realizations per depth · ribbon: replicate range · curve: UMI-anchored effective fit.\n",
      fit_status
    )
  ) +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.caption = element_text(hjust = 0, size = 8.4, color = "#64748B", margin = margin(t = 8)),
    panel.grid.major.y = element_line(color = "#E5E7EB", linewidth = 0.4),
    plot.margin = margin(10, 12, 12, 14)
  )

ggsave(file.path(output_dir, "25_published_pseudotime_mi_scaling.png"), plot,
       width = 8.4, height = 5.8, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "25_published_pseudotime_mi_scaling.pdf"), plot,
       width = 8.4, height = 5.8, bg = "white")

message("Saved published-pseudotime MI scaling to ", output_dir)
