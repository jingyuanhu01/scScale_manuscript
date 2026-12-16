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
  attempts <- attempts[vapply(attempts, function(a) a$convergence == 0L && is.finite(a$value), logical(1L))]
  if (!length(attempts)) stop("No scaling-law fit converged")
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

writeLines('Updated pretraining-cell fits complete', file.path(output_dir, '_SUCCESS'))
print(parameters)
