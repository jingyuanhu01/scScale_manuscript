#!/usr/bin/env Rscript

# Fit the scScale UMI-anchored effective law to held-out DOGMA performance
# after pretraining on 222,000 scTab cells at seven RNA-depth levels.
suppressPackageStartupMessages(library(ggplot2))

methods <- c("pca", "scgpt", "geneformer", "scvi")
method_labels <- c(pca = "PCA", scgpt = "scGPT", geneformer = "Geneformer", scvi = "scVI")
method_colors <- c(pca = "#3267A8", scgpt = "#B04A86", geneformer = "#D97706", scvi = "#4F6F52")
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
target_labels <- c(
  ADT = "Protein (ADT)", ATAC = "Chromatin accessibility (ATAC)",
  CellType = "Cell type", Stimulation = "Stimulation"
)

lab_root <- "@ROOT@"
root <- file.path(lab_root, "work/pretraining_cell_scaling")
package_dir <- file.path(lab_root, "packages/scScale/R")
input_dir <- file.path(root, "outputs/pretraining_umi_scaling/scscale_heldout")
output_dir <- file.path(root, "outputs/pretraining_umi_scaling/fits_anchored")
figure_dir <- file.path(root, "figures/pretraining_umi_scaling_anchored")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
source(file.path(package_dir, "utils.R"))
source(file.path(package_dir, "effective-scaling-fit.R"))

pretraining_cells <- 222000L
input_dimension <- 2000L
analysis_seed <- 20260827L

points <- read.csv(file.path(input_dir, "pretraining_umi_mi_points.csv"), check.names = FALSE)
required <- c(
  "method", "target", "pretraining_seed", "retention_rate",
  "median_umi_per_cell", "I_heldout"
)
if (length(setdiff(required, names(points))) ||
    nrow(points) != 4L * 4L * 7L * 3L ||
    any(!is.finite(points$I_heldout)) ||
    !setequal(unique(points$method), methods) ||
    !setequal(unique(points$target), target_order)) {
  stop("Invalid pretraining UMI point bank")
}

# Each retention rate is one experimental depth. Use its mean observed median
# UMI as the shared x coordinate so the three pretraining seeds are genuine
# replicate observations for inverse-variance weighting.
depth_key <- interaction(points$retention_rate, drop = TRUE)
depth_umi <- vapply(split(points$median_umi_per_cell, depth_key), mean, numeric(1L))
points$U_fit <- unname(depth_umi[as.character(depth_key)])

summaries <- do.call(rbind, lapply(split(
  points, interaction(points$method, points$target, points$retention_rate, drop = TRUE)
), function(block) data.frame(
  method = block$method[[1L]], target = block$target[[1L]],
  retention_rate = block$retention_rate[[1L]], U = unique(block$U_fit),
  n_seeds = nrow(block), mean_I_heldout = mean(block$I_heldout),
  sd_I_heldout = sd(block$I_heldout),
  se_I_heldout = sd(block$I_heldout) / sqrt(nrow(block))
)))
summaries <- summaries[order(
  match(summaries$method, methods), match(summaries$target, target_order), summaries$U
), ]

fits <- list()
parameter_rows <- list()
curve_rows <- list()
calibration_rows <- list()
fit_index <- 0L
for (method in methods) for (target in target_order) {
  fit_index <- fit_index + 1L
  block <- points[points$method == method & points$target == target, , drop = FALSE]
  fit <- suppressWarnings(scscale_effective_fit(
    data = block, d = input_dimension, n_reference = pretraining_cells,
    U_reference = max(block$U_fit), U_col = "U_fit", mi_col = "I_heldout",
    weighting = "inverse_variance", n_starts = 50L,
    seed = analysis_seed + fit_index, control = list(maxit = 20000L)
  ))
  key <- paste(method, target, sep = "::")
  fits[[key]] <- fit
  coefficients <- fit$coefficients
  parameter_rows[[fit_index]] <- data.frame(
    method = method, target = target, input_dimension = input_dimension,
    n_reference = pretraining_cells, n_observations = nrow(block),
    n_depths = length(unique(block$retention_rate)),
    n_seeds = length(unique(block$pretraining_seed)),
    I_infinity = coefficients[["I_infinity"]], C = coefficients[["C"]],
    theta_Y = coefficients[["theta_Y"]], a = coefficients[["a"]],
    b = coefficients[["b"]], I_infinity_identified = fit$I_infinity_identified,
    I_infinity_boundary = fit$I_infinity_boundary, weighting = fit$weighting,
    rmse = fit$metrics$rmse, mae = fit$metrics$mae,
    convergence = fit$optimization$convergence
  )
  U_grid <- seq(0, max(block$U_fit), length.out = 400L)
  curve <- predict(
    fit, newdata = data.frame(n = pretraining_cells, U = U_grid), type = "all"
  )
  curve$method <- method
  curve$target <- target
  curve_rows[[fit_index]] <- curve
  calibration <- fit$calibration
  calibration$method <- method
  calibration$target <- target
  calibration_rows[[fit_index]] <- calibration
}

parameters <- do.call(rbind, parameter_rows)
curves <- do.call(rbind, curve_rows)
calibration <- do.call(rbind, calibration_rows)
write.csv(points, file.path(output_dir, "pretraining_umi_mi_points.csv"), row.names = FALSE)
write.csv(summaries, file.path(output_dir, "pretraining_umi_mi_summary.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "pretraining_umi_anchored_parameters.csv"), row.names = FALSE)
write.csv(curves, file.path(output_dir, "pretraining_umi_anchored_curves.csv"), row.names = FALSE)
write.csv(calibration, file.path(output_dir, "pretraining_umi_anchored_calibration.csv"), row.names = FALSE)
saveRDS(fits, file.path(output_dir, "pretraining_umi_anchored_fits.rds"), compress = FALSE)

target_limits <- setNames(lapply(target_order, function(target) {
  values <- c(
    with(summaries[summaries$target == target, ], mean_I_heldout - sd_I_heldout),
    with(summaries[summaries$target == target, ], mean_I_heldout + sd_I_heldout),
    curves$I_fitted[curves$target == target]
  )
  padding <- max(diff(range(values)) * 0.08, 0.02)
  c(0, max(values) + padding)
}), target_order)

draw_target <- function(target) {
  old <- par(mar = c(5.0, 5.0, 3.5, 1.0), las = 1, mgp = c(2.8, 0.7, 0), tcl = -0.25)
  on.exit(par(old), add = TRUE)
  plot(
    NA, xlim = c(0, max(points$U_fit) * 1.03), ylim = target_limits[[target]],
    xlab = "Median scTab pretraining UMI per cell",
    ylab = "Held-out mutual information (nats)", main = target_labels[[target]], bty = "l"
  )
  abline(h = pretty(target_limits[[target]]), col = "#E5E7EB", lwd = 0.7)
  for (method in methods) {
    curve <- curves[curves$method == method & curves$target == target, ]
    block <- summaries[summaries$method == method & summaries$target == target, ]
    lines(curve$U, curve$I_fitted, col = method_colors[[method]], lwd = 3)
    has_error <- is.finite(block$sd_I_heldout) & block$sd_I_heldout > 1e-8
    lower <- (block$mean_I_heldout - block$sd_I_heldout)[has_error]
    upper <- (block$mean_I_heldout + block$sd_I_heldout)[has_error]
    x_error <- block$U[has_error]
    cap <- max(points$U_fit) * 0.006
    segments(x_error, lower, x_error, upper, col = method_colors[[method]], lwd = 1.6)
    segments(x_error - cap, lower, x_error + cap, lower, col = method_colors[[method]], lwd = 1.6)
    segments(x_error - cap, upper, x_error + cap, upper, col = method_colors[[method]], lwd = 1.6)
    points(block$U, block$mean_I_heldout, pch = 16, col = method_colors[[method]], cex = 1.25)
  }
  legend(
    "bottomright", legend = method_labels[methods], col = method_colors[methods],
    lty = 1, lwd = 3, pch = 16, pt.cex = 1, bty = "n", cex = 0.9
  )
}

for (target in target_order) {
  stem <- paste0(tolower(target), "_all_methods_pretraining_umi_anchored")
  pdf(file.path(figure_dir, paste0(stem, ".pdf")), width = 9.2, height = 6.2)
  draw_target(target); dev.off()
  png(file.path(figure_dir, paste0(stem, ".png")), width = 2300, height = 1550, res = 250)
  draw_target(target); dev.off()
}

draw_grid <- function() {
  old <- par(
    mfrow = c(4, 4), mar = c(2.0, 2.3, 1.8, 0.7), oma = c(3.7, 4.0, 2.2, 0.5),
    las = 1, mgp = c(1.8, 0.45, 0), tcl = -0.2
  )
  on.exit(par(old), add = TRUE)
  for (target in target_order) for (method in methods) {
    block <- summaries[summaries$method == method & summaries$target == target, ]
    curve <- curves[curves$method == method & curves$target == target, ]
    values <- c(
      block$mean_I_heldout - block$sd_I_heldout,
      block$mean_I_heldout + block$sd_I_heldout, curve$I_fitted
    )
    padding <- max(max(values) * 0.06, 0.01)
    plot(
      NA, xlim = c(0, max(points$U_fit) * 1.03),
      ylim = c(0, max(values) + padding),
      xlab = "", ylab = "",
      main = if (target == target_order[[1L]]) method_labels[[method]] else "",
      bty = "l", cex.main = 0.95
    )
    lines(curve$U, curve$I_fitted, col = method_colors[[method]], lwd = 2.8)
    has_error <- is.finite(block$sd_I_heldout) & block$sd_I_heldout > 1e-8
    lower <- (block$mean_I_heldout - block$sd_I_heldout)[has_error]
    upper <- (block$mean_I_heldout + block$sd_I_heldout)[has_error]
    x_error <- block$U[has_error]
    cap <- max(points$U_fit) * 0.004
    segments(x_error, lower, x_error, upper, col = method_colors[[method]], lwd = 1.4)
    segments(x_error - cap, lower, x_error + cap, lower, col = method_colors[[method]], lwd = 1.4)
    segments(x_error - cap, upper, x_error + cap, upper, col = method_colors[[method]], lwd = 1.4)
    points(block$U, block$mean_I_heldout, pch = 16, col = method_colors[[method]], cex = 1.15)
    if (method == methods[[1L]]) mtext(target_labels[[target]], side = 2, line = 2.5, cex = 0.8)
  }
  mtext("Median scTab pretraining UMI per cell", side = 1, outer = TRUE, line = 2.2)
  mtext("Held-out mutual information (nats)", side = 2, outer = TRUE, line = 2.4)
  mtext("Pretraining UMI scaling", side = 3, outer = TRUE, line = 0.7, font = 2)
}

pdf(file.path(figure_dir, "task_by_method_pretraining_umi_anchored_grid.pdf"), width = 13, height = 11)
draw_grid(); dev.off()
png(
  file.path(figure_dir, "task_by_method_pretraining_umi_anchored_grid.png"),
  width = 3250, height = 2750, res = 250
)
draw_grid(); dev.off()

writeLines(c(
  "pretraining UMI anchored fits and figures complete",
  sprintf("n_reference=%d", pretraining_cells),
  sprintf("input_dimension=%d", input_dimension),
  "x_axis=mean observed whole-transcriptome median UMI at each retention rate",
  "uncertainty=mean +/- SD across three independently pretrained models"
), file.path(output_dir, "_SUCCESS"))
