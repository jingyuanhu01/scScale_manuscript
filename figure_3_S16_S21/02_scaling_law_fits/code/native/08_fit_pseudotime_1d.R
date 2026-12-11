#!/usr/bin/env Rscript

# 05: Compute scScale MI between independently generated query/reference
# representations and fit one UMI-anchored effective law per biological task.

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
job_scscale_lib <- Sys.getenv("SCSCALE_R_LIB", "")
preferred_libraries <- c(
  if (nzchar(job_scscale_lib)) job_scscale_lib else NULL,
  file.path(root, "r_libs"),
  file.path(root, ".rlib"),
  .libPaths()
)
.libPaths(unique(preferred_libraries))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_final_audit/01_information_scaling")
pipeline_results <- file.path(work, "results/01_native_pipeline")
input_dir <- file.path(pipeline_results, "01_log_umi_views")
output_dir <- file.path(work, "results/03_pseudotime_1d")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

seed <- 20260819L
n_null <- 20L
manifest <- read.csv(file.path(input_dir, "01_view_manifest.csv"), check.names = FALSE)
manifest$is_reference <- tolower(as.character(manifest$is_reference)) %in%
  c("true", "t", "1")
stopifnot(
  !anyDuplicated(manifest$view_id),
  sum(manifest$is_reference) == 1L,
  all(is.finite(manifest$sampling_rate)),
  all(manifest$sampling_rate > 0 & manifest$sampling_rate <= 1)
)
manifest$U_realized <- manifest$U
manifest$U <- ave(manifest$U_realized, manifest$depth_index, FUN = median)
manifest$calibration_axis <- ifelse(manifest$is_reference, "both", "umi")

tasks <- list(pseudotime = list(step = "03_pseudotime_representations", rank = 1L, entities = "cells"))
pt <- read.csv(gzfile(file.path(pipeline_results, "03_pseudotime_representations/03_pseudotime_values.csv.gz")), stringsAsFactors = FALSE)
read_pt <- function(view) {
 d <- pt[pt$view_id == view, ]
 stopifnot(!anyDuplicated(d$cell_id), nrow(d) == 5868L, all(is.finite(d$pseudotime)))
 m <- matrix(d$pseudotime, nrow=1L, dimnames=list("pseudotime", as.character(d$cell_id)))
 m
}

read_representation <- function(path) {
  frame <- read.csv(gzfile(path), check.names = FALSE, stringsAsFactors = FALSE)
  if (!identical(names(frame)[[1L]], "dimension")) {
    stop("Representation lacks a dimension column: ", path, call. = FALSE)
  }
  dimensions <- frame[[1L]]
  matrix <- as.matrix(frame[-1L])
  storage.mode(matrix) <- "double"
  rownames(matrix) <- dimensions
  if (!nrow(matrix) || !ncol(matrix) || any(!is.finite(matrix))) {
    stop("Invalid representation: ", path, call. = FALSE)
  }
  matrix
}

# The general SVD helper rejects a one-row input (nrow-1 rank cap).
# Use the same scScale overlap estimator directly on centered scalar vectors.
scscale_empirical_mi <- function(x, target, ...) {
 z1 <- matrix(as.numeric(x), ncol=1L)
 z2 <- matrix(as.numeric(target), ncol=1L)
 scScale:::subspace_overlap_mi(z1, z2, eps=1e-12)
}

compute_mi <- function(source, target, rank, null_seed) {
  if (!identical(colnames(source), colnames(target))) {
    stop("Source and target entities are not identically aligned.", call. = FALSE)
  }
  observed <- scscale_empirical_mi(
    x = source,
    target = target,
    r = rank,
    input = "representation",
    target_input = "representation",
    center = TRUE,
    scale = FALSE,
    x_rank = rank,
    y_rank = rank,
    use_irlba = FALSE
  )
  set.seed(null_seed)
  null_values <- replicate(n_null, {
    permutation <- sample.int(ncol(target))
    permuted_target <- target[, permutation, drop = FALSE]
    # Keep the entity identifiers aligned after permuting the target values;
    # otherwise scscale_empirical_mi() correctly realigns columns by name and
    # silently reverses the intended null permutation.
    colnames(permuted_target) <- colnames(source)
    null <- scscale_empirical_mi(
      x = source,
      target = permuted_target,
      r = rank,
      input = "representation",
      target_input = "representation",
      center = TRUE,
      scale = FALSE,
      x_rank = rank,
      y_rank = rank,
      use_irlba = FALSE
    )
    null$mi
  })
  list(
    I_raw = observed$mi,
    pearson_r = cor(as.numeric(source), as.numeric(target)),
    formula_error = abs(observed$mi - (-0.5 * log1p(-min(cor(as.numeric(source), as.numeric(target))^2, 1-1e-12)))),
    I_null_mean = mean(null_values),
    I_null_sd = stats::sd(null_values),
    I_empirical = max(0, observed$mi - mean(null_values)),
    r_eff = observed$r_eff
  )
}

all_points <- list()
all_curves <- list()
all_parameters <- list()
fits <- list()

for (task_name in names(tasks)) {
  task <- tasks[[task_name]]
  representation_dir <- file.path(
    pipeline_results, task$step, "representations"
  )
  target <- read_pt("molecular_reference")
  if (nrow(target) != task$rank) {
    stop(task_name, " target dimension does not equal its prespecified rank.")
  }

  rows <- vector("list", nrow(manifest))
  for (index in seq_len(nrow(manifest))) {
    row <- manifest[index, , drop = FALSE]
    source <- read_pt(row$view_id)
    source <- source[, colnames(target), drop=FALSE]
    if (!identical(dim(source), dim(target))) {
      stop(task_name, " representation dimensions change at ", row$view_id)
    }
    mi <- compute_mi(
      source, target, task$rank,
      null_seed = seed + match(task_name, names(tasks)) * 1000003L + index
    )
    rows[[index]] <- data.frame(
      task = task_name,
      entity_axis = task$entities,
      view_id = row$view_id,
      depth_index = row$depth_index,
      sampling_rate = row$sampling_rate,
      target_U = row$target_U,
      U = row$U,
      U_realized = row$U_realized,
      umi_replicate = row$umi_replicate,
      calibration_axis = row$calibration_axis,
      n = ncol(source),
      d = nrow(source),
      I_raw = mi$I_raw,
      pearson_r = mi$pearson_r,
      formula_error = mi$formula_error,
      I_null_mean = mi$I_null_mean,
      I_null_sd = mi$I_null_sd,
      I_empirical = mi$I_empirical,
      r_eff = mi$r_eff,
      stringsAsFactors = FALSE
    )
    message(
      task_name, " ", row$view_id,
      ": U=", signif(row$U, 5),
      " I=", signif(mi$I_empirical, 6)
    )
  }
  points <- do.call(rbind, rows)
  class(points) <- c("scscale_representation_mi_grid", "data.frame")
  attr(points, "representation_metadata") <- list(
    d = task$rank,
    n_reference = ncol(target),
    U_reference = max(points$U),
    reference_view_id = manifest$view_id[manifest$is_reference],
    design = "umi_only_disjoint_molecular_views",
    target_input = "representation"
  )
  fit <- scscale_effective_fit(
    data = points,
    weighting = "inverse_variance",
    n_starts = 20L,
    seed = seed + match(task_name, names(tasks)) * 10000L,
    I_infinity_max_factor = 2
  )
  prediction_grid <- data.frame(
    U = seq(0, max(points$U), length.out = 500L),
    n = ncol(target)
  )
  curve <- predict(fit, newdata = prediction_grid, type = "all")
  curve$task <- task_name
  parameters <- data.frame(
    task = task_name,
    parameter = names(coef(fit)),
    estimate = unname(coef(fit)),
    rmse = fit$metrics$rmse,
    mae = fit$metrics$mae,
    I_infinity_identified = fit$I_infinity_identified,
    I_infinity_boundary = fit$I_infinity_boundary,
    convergence = fit$optimization$convergence,
    row.names = NULL
  )
  fits[[task_name]] <- fit
  all_points[[task_name]] <- points
  all_curves[[task_name]] <- curve
  all_parameters[[task_name]] <- parameters
  write.csv(points, file.path(output_dir, paste0("05_", task_name, "_mi_points.csv")), row.names = FALSE)
  write.csv(curve, file.path(output_dir, paste0("05_", task_name, "_curve.csv")), row.names = FALSE)
  write.csv(parameters, file.path(output_dir, paste0("05_", task_name, "_parameters.csv")), row.names = FALSE)
  saveRDS(fit, file.path(output_dir, paste0("05_", task_name, "_fit.rds")))
}

points <- do.call(rbind, all_points)
curves <- do.call(rbind, all_curves)
parameters <- do.call(rbind, all_parameters)
write.csv(points, file.path(output_dir, "05_all_representation_mi_points.csv"), row.names = FALSE)
write.csv(curves, file.path(output_dir, "05_all_representation_curves.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "05_all_fit_parameters.csv"), row.names = FALSE)
saveRDS(fits, file.path(output_dir, "05_all_fits.rds"))

summary_points <- aggregate(
  I_empirical ~ task + U,
  points,
  function(values) c(mean = mean(values), sd = if (length(values) > 1L) sd(values) else 0)
)
summary_points <- data.frame(
  task = summary_points$task,
  U = summary_points$U,
  I_mean = summary_points$I_empirical[, "mean"],
  I_sd = summary_points$I_empirical[, "sd"]
)
write.csv(summary_points, file.path(output_dir, "05_representation_mi_summary.csv"), row.names = FALSE)

task_labels <- c(
  clustering = "Clustering representation information",
  pseudotime = "Pseudotime representation information",
  network = "Coexpression-network representation information"
)
points$task_label <- factor(task_labels[points$task], levels = unname(task_labels))
curves$task_label <- factor(task_labels[curves$task], levels = unname(task_labels))
summary_points$task_label <- factor(
  task_labels[summary_points$task], levels = unname(task_labels)
)
plot <- ggplot() +
  geom_ribbon(
    data = summary_points,
    aes(U, ymin = pmax(0, I_mean - I_sd), ymax = I_mean + I_sd),
    fill = "#BFDBFE", alpha = 0.55
  ) +
  geom_line(data = curves, aes(U, I_fitted), color = "#B91C1C", linewidth = 1.15) +
  geom_point(data = points, aes(U, I_empirical), color = "#64748B", alpha = 0.55, size = 1.45) +
  geom_point(data = summary_points, aes(U, I_mean), color = "#111827", size = 2.0) +
  facet_wrap(~ task_label, nrow = 1L, scales = "free_y") +
  labs(
    x = "Median query UMI per cell within 2,000 HVGs",
    y = "Representation information (nats)",
    caption = "Disjoint molecular reference/query views; points are permutation-null corrected."
  ) +
  theme_classic(base_size = 11) +
  theme(strip.text = element_text(face = "bold"))
ggsave(file.path(output_dir, "05_representation_information_scaling.png"), plot,
       width = 11.4, height = 3.8, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "05_representation_information_scaling.pdf"), plot,
       width = 11.4, height = 3.8, bg = "white")

config <- list(
  representation = "direct scalar DPT values, no spline expansion",
  estimator = "scScale::scscale_empirical_mi plus scScale::scscale_effective_fit",
  target = "same task representation independently generated from the fixed molecular reference",
  tasks = tasks,
  null_permutations = n_null,
  null_correction = "max(0, observed MI - mean permuted-entity MI)",
  requested_weighting = "inverse_variance",
  effective_weighting_by_task = lapply(fits, function(fit) fit$weighting),
  weighting_note = paste(
    "scScale falls back to equal weighting when any UMI level has one observation;",
    "the unthinned anchor is intentionally stored once"
  ),
  n_starts = 20L,
  disjoint_molecular_views = TRUE,
  U_axis = "median realized UMI pooled to one common value per target depth",
  sampling_variable = "binomial sampling_rate"
)
write_json(config, file.path(output_dir, "05_manifest.json"), pretty = TRUE, auto_unbox = TRUE)
writeLines("validated", file.path(output_dir, "_SUCCESS"))
message("Saved representation-information scaling results to ", output_dir)
