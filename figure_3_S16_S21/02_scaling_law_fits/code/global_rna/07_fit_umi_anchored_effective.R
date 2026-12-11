#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_file <- file.path(work, "outputs/06_empirical_umi_points/06_empirical_umi_points.csv")
output_dir <- file.path(work, "outputs/07_umi_anchored_effective_fit")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(input_file, check.names = FALSE)
points$U <- ave(
  points$median_hvg_umi,
  points$sampling_rate_of_query_pool,
  FUN = median
)
stopifnot(
  nrow(points) == 42L,
  length(unique(points$U)) == 14L,
  all(is.finite(points$I_empirical)),
  all(points$I_empirical >= 0)
)

fit <- scscale_effective_fit(
  data = points,
  d = 2000,
  n_reference = 5868,
  U_reference = max(points$U),
  U_col = "U",
  mi_col = "I_empirical",
  weighting = "inverse_variance",
  n_starts = 20L,
  seed = 20260819L,
  I_infinity_max_factor = 2
)

grid <- data.frame(
  U = seq(0, max(points$U), length.out = 500),
  n = 5868
)
prediction <- predict(fit, newdata = grid, type = "all")
curve <- prediction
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

summary_points <- aggregate(I_empirical ~ U, points, function(x) c(mean = mean(x), sd = sd(x)))
summary_points <- data.frame(
  U = summary_points$U,
  I_mean = summary_points$I_empirical[, "mean"],
  I_sd = summary_points$I_empirical[, "sd"]
)

write.csv(points, file.path(output_dir, "07_empirical_umi_points.csv"), row.names = FALSE)
write.csv(summary_points, file.path(output_dir, "07_empirical_umi_summary.csv"), row.names = FALSE)
write.csv(calibration, file.path(output_dir, "07_umi_anchored_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "07_umi_anchored_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "07_umi_anchored_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "07_umi_anchored_effective_fit.rds"))

config <- list(
  estimator = "scScale::scscale_effective_fit",
  response = "permutation-null-corrected empirical rank-8 subspace MI",
  d = 2000,
  n_reference = 5868,
  n_replicates = 3,
  weighting = "inverse_variance",
  n_starts = 20,
  curve_range = "observed empirical UMI range only",
  theoretical_spike_MI_used = FALSE,
  disjoint_molecular_views = TRUE
)
write_json(config, file.path(output_dir, "07_config.json"), pretty = TRUE, auto_unbox = TRUE)

plot <- ggplot() +
  geom_ribbon(
    data = summary_points,
    aes(x = U, ymin = pmax(0, I_mean - I_sd), ymax = I_mean + I_sd),
    fill = "#BFDBFE", alpha = 0.55
  ) +
  geom_line(data = curve, aes(U, I_fitted), color = "#1D4ED8", linewidth = 1.15) +
  geom_point(data = points, aes(U, I_empirical), color = "#64748B", alpha = 0.62, size = 1.65) +
  geom_point(data = summary_points, aes(U, I_mean), color = "#0F172A", size = 2.35) +
  labs(
    title = "UMI-anchored empirical information scaling",
    subtitle = "Rank-8 disjoint molecular views · 2,000 fixed HVGs · three replicates",
    x = "Median query UMI per cell within 2,000 HVGs",
    y = "Empirical subspace information (nats)",
    caption = "Curve: scScale effective fit to empirical MI points. Points are permutation-null corrected."
  ) +
  theme_classic(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))

ggsave(file.path(output_dir, "07_umi_anchored_effective_fit.png"), plot,
       width = 7.8, height = 5.3, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "07_umi_anchored_effective_fit.pdf"), plot,
       width = 7.8, height = 5.3, bg = "white")

message("Saved empirical UMI-anchored effective fit to ", output_dir)
