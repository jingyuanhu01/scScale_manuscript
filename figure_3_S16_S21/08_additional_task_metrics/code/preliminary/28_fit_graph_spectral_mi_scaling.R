#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scScale)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_dir <- file.path(work, "outputs/27_graph_spectral_mi")
output_dir <- file.path(work, "outputs/28_graph_spectral_mi_scaling")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

points <- read.csv(file.path(input_dir, "27_graph_spectral_mi_points.csv"), check.names = FALSE)
points$U <- ave(points$median_hvg_umi, points$sampling_rate_of_query_pool, FUN = median)
theta_Y <- unique(points$theta_Y_effective_fixed)
stopifnot(
  nrow(points) == 42L,
  length(unique(points$sampling_rate_of_query_pool)) == 14L,
  all(table(points$sampling_rate_of_query_pool) == 3L),
  all(is.finite(points$I_empirical)), all(points$I_empirical >= 0),
  all(points$graph_rank == 8L), all(points$n_graph_genes == 2000L),
  length(theta_Y) == 1L, is.finite(theta_Y), theta_Y > 0, theta_Y < 1
)

summarize_points <- function(data) {
  levels <- sort(unique(data$U))
  rows <- lapply(levels, function(level) {
    values <- data$I_empirical[data$U == level]
    data.frame(
      U = level, I_mean = mean(values), I_sd = sd(values),
      I_min = min(values), I_max = max(values),
      I_variance = var(values) / length(values), n_replicates = length(values)
    )
  })
  out <- do.call(rbind, rows)
  positive <- out$I_variance[is.finite(out$I_variance) & out$I_variance > 0]
  variance_floor <- max(median(positive) * 0.05, .Machine$double.eps)
  out$weight <- 1 / pmax(out$I_variance, variance_floor)
  out$weight <- out$weight / mean(out$weight)
  out
}

profile_intercept <- function(y, g, w, C, ceiling_min, ceiling_max, g_zero) {
  lower <- max(ceiling_min, C * g_zero)
  if (!is.finite(lower) || lower > ceiling_max) return(NULL)
  I_free <- sum(w * (y + C * g)) / sum(w)
  I_infinity <- min(max(I_free, lower), ceiling_max)
  fitted <- I_infinity - C * g
  list(
    I_infinity = I_infinity,
    fitted = fitted,
    objective = sum(w * (y - fitted)^2)
  )
}

calibration <- summarize_points(points)
d <- 2000
n_reference <- 5868
graph_rank <- 8
C_fixed <- graph_rank / 2
U_scale <- max(calibration$U)
ceiling_min <- max(calibration$I_mean)
ceiling_max <- 2 * ceiling_min

evaluate_shape <- function(par, details = FALSE) {
  if (length(par) != 2L || any(!is.finite(par))) return(if (details) NULL else .Machine$double.xmax / 100)
  a <- exp(pmin(pmax(par[1], -30), 30))
  b <- exp(pmin(pmax(par[2], -30), 30)) / U_scale
  theta_X <- scscale_effective_recoverability(a + b * calibration$U, n_reference, d)
  theta_X_zero <- scscale_effective_recoverability(a, n_reference, d)
  g <- log((1 - theta_X * theta_Y) / (1 - theta_Y))
  g_zero <- log((1 - theta_X_zero * theta_Y) / (1 - theta_Y))
  linear <- profile_intercept(
    calibration$I_mean, g, calibration$weight, C_fixed,
    ceiling_min, ceiling_max, g_zero
  )
  if (is.null(linear) || !is.finite(linear$objective)) {
    return(if (details) NULL else .Machine$double.xmax / 100)
  }
  if (!details) return(linear$objective)
  list(a = a, b = b, theta_X = theta_X, g = g, g_zero = g_zero, linear = linear)
}

q_start <- max(1, 1.5 * sqrt(d / n_reference))
par0 <- c(log(max(0.1 * q_start, 1e-12)), log(max(0.9 * q_start, 1e-12)))
set.seed(20260819)
starts <- c(list(par0), lapply(seq_len(29L), function(i) par0 + rnorm(2, sd = 1.5)))
optimizations <- lapply(starts, function(initial) {
  optim(initial, evaluate_shape, method = "Nelder-Mead", control = list(maxit = 5000))
})
values <- vapply(optimizations, function(x) x$value, numeric(1))
best_index <- which.min(values)
optimization <- optimizations[[best_index]]
details <- evaluate_shape(optimization$par, details = TRUE)
if (is.null(details)) stop("Fixed-theta graph scaling fit failed")

parameters <- data.frame(
  parameter = c("I_infinity", "C_fixed_rank_over_2", "theta_Y_fixed", "a", "b"),
  estimate = c(details$linear$I_infinity, C_fixed, theta_Y, details$a, details$b)
)
calibration$theta_X <- details$theta_X
calibration$I_fitted <- details$linear$fitted
calibration$residual <- calibration$I_mean - calibration$I_fitted
rmse <- sqrt(mean(calibration$residual^2))
mae <- mean(abs(calibration$residual))
boundary <- if (abs(details$linear$I_infinity - ceiling_max) <= 1e-6 * max(1, ceiling_max)) {
  "upper"
} else if (abs(details$linear$I_infinity - ceiling_min) <= 1e-6 * max(1, ceiling_min)) {
  "lower"
} else "none"
parameters$rmse <- rmse
parameters$mae <- mae
parameters$I_infinity_identified <- boundary != "upper"
parameters$I_infinity_boundary <- boundary
parameters$convergence <- optimization$convergence

curve <- data.frame(U = seq(min(calibration$U), max(calibration$U), length.out = 500))
curve$theta_X <- scscale_effective_recoverability(details$a + details$b * curve$U, n_reference, d)
curve$I_fitted <- details$linear$I_infinity - C_fixed *
  log((1 - curve$theta_X * theta_Y) / (1 - theta_Y))

write.csv(points, file.path(output_dir, "28_graph_spectral_mi_points.csv"), row.names = FALSE)
write.csv(calibration, file.path(output_dir, "28_graph_spectral_mi_calibration.csv"), row.names = FALSE)
write.csv(curve, file.path(output_dir, "28_graph_spectral_mi_curve.csv"), row.names = FALSE)
write.csv(parameters, file.path(output_dir, "28_graph_spectral_mi_fit_parameters.csv"), row.names = FALSE)
saveRDS(list(
  parameters = parameters, calibration = calibration, curve = curve,
  optimization = optimization, theta_Y_fixed = theta_Y,
  C_fixed = C_fixed, d = d, n_reference = n_reference
), file.path(output_dir, "28_graph_spectral_mi_fixed_theta_fit.rds"))

config <- list(
  estimator = "UMI-anchored effective model with independently fixed theta_Y",
  response = "permutation-null-corrected rank-8 graph-spectral empirical MI",
  theta_Y_fixed = theta_Y,
  theta_Y_source = paste(
    "five donor/time/cell-type-balanced split-half reference graph comparisons;",
    "Spearman-Brown full-reference correction; information-equivalent scalar"
  ),
  theta_Y_fitted_to_curve = FALSE,
  C_fixed = C_fixed,
  C_definition = "graph rank / 2, from the rank-r Gaussian MI sum",
  C_fitted_to_curve = FALSE,
  graph_rank = graph_rank, d = d, n_reference = n_reference,
  weighting = "inverse variance", n_starts = 30,
  curve_range = "observed empirical UMI range only"
)
write_json(config, file.path(output_dir, "28_config.json"), pretty = TRUE, auto_unbox = TRUE)

fit_status <- if (boundary != "upper") {
  sprintf("Estimated plateau = %.3f nats; fixed graph theta_Y = %.3f.", details$linear$I_infinity, theta_Y)
} else {
  sprintf("Plateau not identified; fixed graph theta_Y = %.3f.", theta_Y)
}

plot <- ggplot() +
  geom_ribbon(
    data = calibration, aes(x = U, ymin = I_min, ymax = I_max),
    fill = "#DBEAFE", alpha = 0.72
  ) +
  geom_line(data = curve, aes(U, I_fitted), color = "#2563EB", linewidth = 1.2) +
  geom_point(data = points, aes(U, I_empirical), color = "#64748B", alpha = 0.55, size = 1.65) +
  geom_point(data = calibration, aes(U, I_mean), color = "#0F172A", size = 2.45) +
  scale_x_continuous(limits = c(0, 455), expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.07))) +
  labs(
    title = "Gene-gene coexpression network information across RNA depth",
    subtitle = "Rank-8 reference versus thinned-query graph eigenspaces",
    x = "Median query UMI per cell within 2,000 HVGs",
    y = "Empirical graph information (nats)",
    caption = paste(
      "Points: three thinning realizations per depth · ribbon: replicate range · curve: UMI-anchored fit with fixed graph theta_Y and C = rank/2.\n",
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

ggsave(file.path(output_dir, "28_graph_spectral_mi_scaling.png"), plot,
       width = 8.4, height = 5.8, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "28_graph_spectral_mi_scaling.pdf"), plot,
       width = 8.4, height = 5.8, bg = "white")

cat("Saved fixed-theta graph-spectral MI scaling to ", output_dir, "\n", sep = "")
