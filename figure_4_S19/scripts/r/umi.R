output_dir <- input_dir <- "."
methods <- c("pca", "scgpt", "geneformer", "scvi")
method_labels <- c(pca = "PCA", scgpt = "scGPT", geneformer = "Geneformer", scvi = "scVI")
method_colors <- c(pca = "#3267A8", scgpt = "#B04A86", geneformer = "#D97706", scvi = "#4F6F52")
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
target_labels <- c(
  ADT = "Protein (ADT)", ATAC = "Chromatin accessibility (ATAC)",
  CellType = "Cell type", Stimulation = "Stimulation"
)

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
  curve <- data.frame(n=pretraining_cells,U=U_grid,I_fitted=do.call(scscale_effective_mi,c(list(n=pretraining_cells,U=U_grid,d=input_dimension),as.list(coefficients[c("I_infinity","C","theta_Y","a","b")]))))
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
