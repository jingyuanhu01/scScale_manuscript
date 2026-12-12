#!/usr/bin/env Rscript

root <- "/n/holylabs/rongma_lab/Lab/scaling_law"
work <- file.path(root, "jingyuan/tcell_information_scaling")
input_file <- file.path(work, "outputs/05_pca_information/05_pca_information_points.csv")
output_dir <- file.path(work, "outputs/06_scaling_fit")
package_dir <- file.path(root, "packages/scScale/R")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages(library(ggplot2))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

source(file.path(package_dir, "utils.R"))
source(file.path(package_dir, "effective-scaling-fit.R"))

points <- read.csv(input_file, check.names = FALSE)
points$U <- ave(points$median_hvg_umi, points$fraction_of_query_pool, FUN = median)
stopifnot(nrow(points) == 50L, length(unique(points$U)) == 10L, all(points$I_empirical >= 0))

fit <- scscale_effective_fit(
  data = points,
  d = 2000,
  n_reference = 20000,
  U_reference = max(points$U),
  U_col = "U",
  mi_col = "I_empirical",
  weighting = "inverse_variance",
  n_starts = 20L,
  seed = 20260813L,
  I_infinity_max_factor = 2
)

grid <- data.frame(U = seq(0, max(points$median_hvg_umi) * 1.15, length.out = 400), n = 20000)
grid$I_fitted <- as.numeric(predict(fit, newdata = grid))
calibration <- fit$calibration
parameters <- data.frame(parameter = names(coef(fit)), estimate = unname(coef(fit)))
parameters$rmse <- fit$metrics$rmse
parameters$mae <- fit$metrics$mae
parameters$I_infinity_identified <- fit$I_infinity_identified
parameters$I_infinity_boundary <- fit$I_infinity_boundary

write.csv(calibration, file.path(output_dir, "06_scaling_calibration.csv"), row.names = FALSE)
write.csv(grid, file.path(output_dir, "06_scaling_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "06_scaling_parameters.csv"), row.names = FALSE)
saveRDS(fit, file.path(output_dir, "06_scaling_fit.rds"))

summary_points <- aggregate(I_empirical ~ U, points, function(x) c(mean = mean(x), sd = sd(x)))
summary_points <- data.frame(
  U = summary_points$U,
  I_mean = summary_points$I_empirical[, "mean"],
  I_sd = summary_points$I_empirical[, "sd"]
)

plot <- ggplot() +
  geom_ribbon(
    data = summary_points,
    aes(x = U, ymin = pmax(0, I_mean - I_sd), ymax = I_mean + I_sd),
    fill = "#bfdbfe", alpha = 0.55
  ) +
  geom_line(data = grid, aes(U, I_fitted), color = "#1d4ed8", linewidth = 1.1) +
  geom_point(data = points, aes(U, I_empirical), color = "#334155", alpha = 0.5, size = 1.7) +
  geom_point(data = summary_points, aes(U, I_mean), color = "#0f172a", size = 2.4) +
  labs(
    title = "T-cell PCA information scaling with RNA depth",
    subtitle = "20,000 CD4 T cells across activation time and lineage; rank-20 disjoint molecular views",
    x = "Median query UMI across 2,000 HVGs per cell",
    y = "Recoverable PCA information (nats)"
  ) +
  theme_classic(base_size = 12) +
  theme(plot.title = element_text(face = "bold"))

ggsave(file.path(output_dir, "06_tcell_pca_information_scaling.png"), plot, width = 7.6, height = 5.0, dpi = 240)
ggsave(file.path(output_dir, "06_tcell_pca_information_scaling.pdf"), plot, width = 7.6, height = 5.0)
message("Saved step 06 outputs to ", output_dir)
