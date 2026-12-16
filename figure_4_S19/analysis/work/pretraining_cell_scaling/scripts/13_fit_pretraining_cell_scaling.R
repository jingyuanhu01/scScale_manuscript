#!/usr/bin/env Rscript

# Fit saturating power laws to held-out DOGMA MI versus scTab pretraining cells.

args <- commandArgs(trailingOnly = TRUE)
analysis_mode <- if (length(args)) tolower(args[[1L]]) else "legacy"
if (!analysis_mode %in% c("legacy", "scscale")) stop("analysis mode must be legacy or scscale")
methods <- c("pca", "scgpt", "geneformer", "scvi")
method_labels <- c(pca = "PCA", scgpt = "scGPT", geneformer = "Geneformer", scvi = "scVI")
method_colors <- c(pca = "#3267A8", scgpt = "#B04A86", geneformer = "#D97706", scvi = "#4F6F52")
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
target_labels <- c(ADT = "Protein (ADT)", ATAC = "Chromatin accessibility (ATAC)",
  CellType = "Cell type", Stimulation = "Stimulation")
root <- "@ROOT@/work/pretraining_cell_scaling"
suffix <- if (analysis_mode == "scscale") "_scscale" else ""
output_dir <- file.path(root, paste0("outputs/pretraining_cell_scaling_fits", suffix))
figure_dir <- file.path(root, paste0("figures/pretraining_cell_scaling_fits", suffix))
combined_figure_dir <- file.path(root,
  paste0("figures/pretraining_cell_scaling_fits", suffix, "_combined_by_task"))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(combined_figure_dir, recursive = TRUE, showWarnings = FALSE)

point_file <- function(method) file.path(root, sprintf(
  "outputs/dogma_%s_mi/%s_pretraining_mi_points.csv", method, method))
points <- if (analysis_mode == "scscale") {
  values <- read.csv(file.path(root,
    "outputs/scscale_heldout_pretraining/scscale_outer_pretraining_points.csv"), check.names = FALSE)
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
if (nrow(points) != 4L * 4L * 8L * 3L || any(!is.finite(points$I_heldout)) ||
    !setequal(unique(points$target), target_order)) stop("Invalid combined MI point bank")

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

# I(N) = I_infinity - A (N/N_min)^(-alpha), A >= 0. The fit uses all
# seed-level observations equally; seed variation is shown rather than hidden
# in an inverse-variance weight estimated from only three seeds.
fit_power_law <- function(block) {
  n0 <- min(block$pretraining_cells)
  x <- block$pretraining_cells / n0
  y <- block$I_heldout
  y_range <- max(diff(range(y)), 0.05)
  lower <- c(I_infinity = max(y), A = 0, alpha = 0.01)
  upper <- c(I_infinity = max(y) + 10 * y_range, A = 20 * y_range, alpha = 2)
  objective <- function(par) sum((y - (par[[1L]] - par[[2L]] * x^(-par[[3L]])))^2)
  starts <- expand.grid(
    I_infinity = max(y) + y_range * c(0.02, 0.25, 1, 3),
    A = y_range * c(0.05, 0.5, 2, 8), alpha = c(0.05, 0.15, 0.4, 1)
  )
  attempts <- lapply(seq_len(nrow(starts)), function(index) tryCatch(
    optim(as.numeric(starts[index, ]), objective, method = "L-BFGS-B",
      lower = lower, upper = upper, control = list(maxit = 20000)),
    error = function(error) NULL))
  attempts <- attempts[!vapply(attempts, is.null, logical(1L))]
  if (!length(attempts)) stop("All scaling-law fits failed")
  fit <- attempts[[which.min(vapply(attempts, `[[`, numeric(1L), "value"))]]
  names(fit$par) <- names(lower)
  fitted <- fit$par[["I_infinity"]] - fit$par[["A"]] * x^(-fit$par[["alpha"]])
  sst <- sum((y - mean(y))^2)
  r_squared <- if (sst > 0) 1 - sum((y - fitted)^2) / sst else NA_real_
  log_fit <- lm(I_heldout ~ log2(pretraining_cells) + factor(sampling_seed), data = block)
  coefficient <- summary(log_fit)$coefficients["log2(pretraining_cells)", ]
  list(
    coefficients = fit$par, convergence = fit$convergence,
    rmse = sqrt(mean((y - fitted)^2)), r_squared = r_squared,
    log2_slope = unname(coefficient[["Estimate"]]),
    log2_slope_se = unname(coefficient[["Std. Error"]]),
    log2_slope_p = unname(coefficient[["Pr(>|t|)"]]),
    boundary = fit$par[["A"]] < 1e-6 * y_range ||
      fit$par[["I_infinity"]] > upper[["I_infinity"]] * 0.999 ||
      fit$par[["alpha"]] < 0.0101 || fit$par[["alpha"]] > 1.999,
    n0 = n0
  )
}

fits <- list(); parameter_rows <- list(); curve_rows <- list(); index <- 0L
for (method in methods) for (target in target_order) {
  index <- index + 1L
  block <- points[points$method == method & points$target == target, ]
  fit <- fit_power_law(block)
  key <- paste(method, target, sep = "::")
  fits[[key]] <- fit
  parameter_rows[[index]] <- data.frame(
    method = method, target = target, n_observations = nrow(block),
    n_sizes = length(unique(block$pretraining_cells)), n_seeds = length(unique(block$sampling_seed)),
    I_infinity = fit$coefficients[["I_infinity"]], A = fit$coefficients[["A"]],
    alpha = fit$coefficients[["alpha"]], N_reference = fit$n0,
    rmse = fit$rmse, r_squared = fit$r_squared,
    log2_slope = fit$log2_slope, log2_slope_se = fit$log2_slope_se,
    log2_slope_p = fit$log2_slope_p, boundary_fit = fit$boundary,
    convergence = fit$convergence
  )
  grid <- exp(seq(log(min(block$pretraining_cells)), log(max(block$pretraining_cells)), length.out = 400L))
  curve_rows[[index]] <- data.frame(
    method = method, target = target, pretraining_cells = grid,
    I_fitted = fit$coefficients[["I_infinity"]] - fit$coefficients[["A"]] *
      (grid / fit$n0)^(-fit$coefficients[["alpha"]])
  )
}
parameters <- do.call(rbind, parameter_rows)
curves <- do.call(rbind, curve_rows)
write.csv(points, file.path(output_dir, "pretraining_cell_mi_points_all_methods.csv"), row.names = FALSE)
write.csv(summaries, file.path(output_dir, "pretraining_cell_mi_summary_all_methods.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "pretraining_cell_scaling_parameters.csv"), row.names = FALSE)
write.csv(curves, file.path(output_dir, "pretraining_cell_scaling_curves.csv"), row.names = FALSE)
saveRDS(fits, file.path(output_dir, "pretraining_cell_scaling_fits.rds"))

target_limits <- setNames(lapply(target_order, function(target) {
  summary_block <- summaries[summaries$target == target, ]
  curve_block <- curves[curves$target == target, ]
  values <- c(summary_block$mean_I_heldout - summary_block$sd_I_heldout,
    summary_block$mean_I_heldout + summary_block$sd_I_heldout, curve_block$I_fitted)
  padding <- max(diff(range(values)) * 0.08, 0.02)
  c(max(0, min(values) - padding), max(values) + padding)
}), target_order)

draw_method <- function(method) {
  old <- par(mfrow = c(2, 2), mar = c(4.5, 4.7, 3.5, 1.0), oma = c(1.0, 0.5, 3.4, 0.5),
    las = 1, mgp = c(2.6, 0.65, 0), tcl = -0.25)
  on.exit(par(old), add = TRUE)
  color <- method_colors[[method]]
  for (target in target_order) {
    raw <- points[points$method == method & points$target == target, ]
    summary_block <- summaries[summaries$method == method & summaries$target == target, ]
    curve <- curves[curves$method == method & curves$target == target, ]
    fit <- fits[[paste(method, target, sep = "::")]]
    x_limit <- c(0, max(raw$pretraining_cells) * 1.02)
    x_ticks <- c(seq(0, 200000, by = 50000), 222000)
    plot(NA, xlim = x_limit, ylim = target_limits[[target]],
      xaxt = "n", xlab = "scTab pretraining cells", ylab = "Held-out mutual information (nats)",
      main = target_labels[[target]], bty = "l", col.axis = "#475569", col.lab = "#1F2937")
    abline(h = pretty(target_limits[[target]]), col = "#E5E7EB", lwd = 0.7)
    axis(1, at = x_ticks,
      labels = format(x_ticks, big.mark = ",", scientific = FALSE), las = 2, cex.axis = 0.72,
      col.axis = "#475569")
    seed_multipliers <- 2 ^ c(`0` = -0.035, `1` = 0, `2` = 0.035)
    points(raw$pretraining_cells * seed_multipliers[as.character(raw$sampling_seed)],
      raw$I_heldout, pch = 21, bg = "white", col = "#9CA3AF", cex = 0.75)
    arrows(summary_block$pretraining_cells, summary_block$mean_I_heldout - summary_block$sd_I_heldout,
      summary_block$pretraining_cells, summary_block$mean_I_heldout + summary_block$sd_I_heldout,
      angle = 90, code = 3, length = 0.035, col = color, lwd = 1.2)
    lines(curve$pretraining_cells, curve$I_fitted, col = color, lwd = 2.2)
    points(summary_block$pretraining_cells, summary_block$mean_I_heldout,
      pch = 21, bg = color, col = "white", lwd = 0.8, cex = 1.05)
    fit_note <- if (fit$boundary) "boundary/weak fit" else sprintf("alpha = %.2f; R2 = %.2f",
      fit$coefficients[["alpha"]], fit$r_squared)
    legend("bottomright", legend = fit_note, bty = "n", text.col = "#475569", cex = 0.78)
  }
  mtext(sprintf("%s pretraining-cell scaling", method_labels[[method]]), side = 3, outer = TRUE,
    line = 1.8, font = 2, cex = 1.25, col = "#111827")
  subtitle <- if (analysis_mode == "scscale") {
    "scScale held-out CCA: 16,524 training / 5,000 fixed test cells; mean ± SD over pretraining seeds"
  } else "Mean ± SD across three nested scTab sampling seeds; curve: saturating power law"
  mtext(subtitle,
    side = 3, outer = TRUE, line = 0.4, cex = 0.86, col = "#475569")
}

for (method in methods) {
  pdf(file.path(figure_dir, sprintf("%s_pretraining_cell_scaling.pdf", method)), width = 11, height = 8.5)
  draw_method(method); dev.off()
  png(file.path(figure_dir, sprintf("%s_pretraining_cell_scaling.png", method)),
    width = 2400, height = 1850, res = 220)
  draw_method(method); dev.off()
}

draw_target <- function(target) {
  old <- par(mar = c(5.2, 5.1, 4.6, 1.2), las = 1,
    mgp = c(2.9, 0.75, 0), tcl = -0.25)
  on.exit(par(old), add = TRUE)
  x_limit <- c(0, max(points$pretraining_cells) * 1.02)
  x_ticks <- c(seq(0, 200000, by = 50000), 222000)
  plot(NA, xlim = x_limit, ylim = target_limits[[target]], xaxt = "n",
    xlab = "scTab pretraining cells", ylab = "Held-out mutual information (nats)",
    main = target_labels[[target]], bty = "l", col.axis = "#475569",
    col.lab = "#1F2937", col.main = "#111827", font.main = 2, cex.main = 1.25)
  abline(h = pretty(target_limits[[target]]), col = "#E5E7EB", lwd = 0.7)
  axis(1, at = x_ticks,
    labels = format(x_ticks, big.mark = ",", scientific = FALSE), las = 2,
    cex.axis = 0.78, col.axis = "#475569")

  # Curves are drawn first so seed-level observations remain visible.
  for (method in methods) {
    curve <- curves[curves$method == method & curves$target == target, ]
    lines(curve$pretraining_cells, curve$I_fitted, col = method_colors[[method]],
      lty = 1, lwd = 2.5)
  }

  # Small fixed horizontal offsets expose all 12 seed/method observations at
  # each cell number; filled summary symbols stay at the true cell count.
  method_offsets <- c(pca = -540, scgpt = -180, geneformer = 180, scvi = 540)
  seed_offsets <- c(`0` = -120, `1` = 0, `2` = 120)
  for (method in methods) {
    raw <- points[points$method == method & points$target == target, ]
    summary_block <- summaries[summaries$method == method & summaries$target == target, ]
    jittered_x <- raw$pretraining_cells + method_offsets[[method]] +
      seed_offsets[as.character(raw$sampling_seed)]
    points(jittered_x, raw$I_heldout, pch = 16,
      col = adjustcolor(method_colors[[method]], alpha.f = 0.55), cex = 0.68)
    points(summary_block$pretraining_cells, summary_block$mean_I_heldout,
      pch = 16, col = method_colors[[method]], cex = 1.02)
  }
  legend("topleft", legend = method_labels[methods], col = method_colors[methods],
    lty = 1, lwd = 2.5, pch = 16, pt.cex = 0.9, horiz = TRUE, bty = "n",
    text.col = "#1F2937", cex = 0.88, inset = c(0, 0.01))
}

target_file_stems <- c(ADT = "adt", ATAC = "atac", CellType = "cell_type",
  Stimulation = "stimulation")
for (target in target_order) {
  stem <- sprintf("%s_all_methods_pretraining_cell_scaling", target_file_stems[[target]])
  pdf(file.path(combined_figure_dir, paste0(stem, ".pdf")), width = 9.2, height = 6.2)
  draw_target(target); dev.off()
  png(file.path(combined_figure_dir, paste0(stem, ".png")),
    width = 2300, height = 1550, res = 250)
  draw_target(target); dev.off()
}

draw_task_method_grid <- function() {
  old <- par(mfrow = c(length(target_order), length(methods)),
    mar = c(1.2, 2.4, 1.2, 0.8), oma = c(4.2, 4.3, 3.0, 4.8),
    las = 1, mgp = c(2.2, 0.45, 0), tcl = -0.20)
  on.exit(par(old), add = TRUE)
  x_limit <- c(0, max(points$pretraining_cells) * 1.02)
  x_ticks <- c(0, 100000, 200000)
  for (target_index in seq_along(target_order)) {
    target <- target_order[[target_index]]
    for (method_index in seq_along(methods)) {
      method <- methods[[method_index]]
      summary_block <- summaries[summaries$method == method & summaries$target == target, ]
      curve <- curves[curves$method == method & curves$target == target, ]
      panel_values <- c(summary_block$mean_I_heldout - summary_block$sd_I_heldout,
        summary_block$mean_I_heldout + summary_block$sd_I_heldout, curve$I_fitted)
      panel_padding <- max(diff(range(panel_values)) * 0.10,
        max(abs(panel_values)) * 0.015, 0.002)
      panel_limit <- c(max(0, min(panel_values) - panel_padding),
        max(panel_values) + panel_padding)
      plot(NA, xlim = x_limit, ylim = panel_limit, xaxt = "n", yaxt = "n",
        xlab = "", ylab = "", main = "", bty = "l",
        col.axis = "#475569", col.lab = "#1F2937")
      panel_ticks <- pretty(panel_limit, n = 4)
      abline(h = panel_ticks, col = "#E5E7EB", lwd = 0.55)
      if (target_index == length(target_order)) {
        axis(1, at = x_ticks, labels = c("0", "100k", "200k"),
          cex.axis = 0.68, col.axis = "#475569")
      }
      axis(2, at = panel_ticks, cex.axis = 0.58, col.axis = "#475569")
      lines(curve$pretraining_cells, curve$I_fitted,
        col = method_colors[[method]], lwd = 2.8)
      arrows(summary_block$pretraining_cells,
        summary_block$mean_I_heldout - summary_block$sd_I_heldout,
        summary_block$pretraining_cells,
        summary_block$mean_I_heldout + summary_block$sd_I_heldout,
        angle = 90, code = 3, length = 0.030,
        col = method_colors[[method]], lwd = 1.5)
      points(summary_block$pretraining_cells, summary_block$mean_I_heldout,
        pch = 16, col = method_colors[[method]], cex = 1.0)
      if (target_index == 1L) {
        mtext(method_labels[[method]], side = 3, line = 0.25, font = 2,
          cex = 0.90, col = "#111827")
      }
      if (method_index == length(methods)) {
        mtext(target_labels[[target]], side = 4, line = 1.0, las = 3,
          font = 2, cex = 0.82, col = "#111827")
      }
    }
  }
  mtext("scTab pretraining cells", side = 1, outer = TRUE, line = 2.5,
    cex = 1.0, col = "#1F2937")
  mtext("Held-out mutual information (nats)", side = 2, outer = TRUE, line = 2.7,
    las = 0, cex = 1.0, col = "#1F2937")
  mtext("Pretraining-cell scaling by task and method", side = 3, outer = TRUE,
    line = 1.5, font = 2, cex = 1.15, col = "#111827")
}

grid_stem <- "task_by_method_pretraining_cell_scaling_grid"
pdf(file.path(combined_figure_dir, paste0(grid_stem, ".pdf")), width = 13.0, height = 11.0)
draw_task_method_grid(); dev.off()
png(file.path(combined_figure_dir, paste0(grid_stem, ".png")),
  width = 3250, height = 2750, res = 250)
draw_task_method_grid(); dev.off()

writeLines("All method-specific and combined-by-task pretraining-cell scaling figures complete",
  file.path(output_dir, "_SUCCESS"))
print(parameters)
