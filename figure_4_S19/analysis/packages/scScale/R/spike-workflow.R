scscale_check_spike_fit <- function(fit) {
  if (!inherits(fit, "scscale_spike_fit")) {
    stop("fit must be a scscale_spike_fit object.", call. = FALSE)
  }
  invisible(fit)
}

scscale_spike_infinity <- function(fit, eps = 1e-12) {
  scscale_check_spike_fit(fit)
  P <- fit$alignment$P
  theta_X <- rep(1, nrow(P))
  theta_Y <- fit$y$parameters$theta_ref[seq_len(ncol(P))]
  details <- scscale_low_rank_mi(
    theta_X,
    theta_Y,
    P = P,
    eps = eps
  )
  list(
    theta_X = theta_X,
    theta_Y = theta_Y,
    gamma = details$gamma,
    mi = details$mi
  )
}

scscale_spike_state <- function(fit, n, sampling_rate, eps = 1e-12) {
  scscale_check_spike_fit(fit)
  n <- as.numeric(n)
  sampling_rate <- as.numeric(sampling_rate)
  if (length(n) != 1L || !is.finite(n) || n <= 0) {
    stop("n must be one positive finite cell number.", call. = FALSE)
  }
  if (length(sampling_rate) != 1L ||
      !is.finite(sampling_rate) ||
      sampling_rate <= 0) {
    stop("sampling_rate must be one positive finite value.", call. = FALSE)
  }

  x_parameters <- fit$x$parameters
  y_parameters <- fit$y$parameters
  U <- sampling_rate * fit$reference$median_umi_per_cell_X
  q_X <- pmax(x_parameters$q_intercept_a + x_parameters$q_slope_b * U, 0)
  c_X <- fit$reference$p_X / n
  c_Y <- fit$reference$p_Y / n
  q_Y <- y_parameters$q_ref
  theta_X <- scscale_recoverability(q_X, c_X = c_X)
  theta_Y <- y_parameters$theta_ref
  ceiling <- scscale_spike_infinity(fit, eps = eps)
  theta_X_infinity <- ceiling$theta_X
  theta_Y_infinity <- ceiling$theta_Y
  details <- scscale_low_rank_mi(
    theta_X,
    theta_Y,
    P = fit$alignment$P,
    eps = eps
  )

  list(
    n = n,
    sampling_rate = sampling_rate,
    U = U,
    c_X = c_X,
    c_Y = c_Y,
    q_X = q_X,
    q_Y = q_Y,
    theta_X = theta_X,
    theta_Y = theta_Y,
    theta_X_infinity = theta_X_infinity,
    theta_Y_infinity = theta_Y_infinity,
    P = fit$alignment$P,
    gamma = details$gamma,
    gamma_infinity = ceiling$gamma,
    I_theory = details$mi,
    I_infinity = ceiling$mi,
    effective_rank = length(details$gamma)
  )
}

scscale_spike_grid <- function(fit, n, sampling_rate, eps = 1e-12) {
  scscale_check_spike_fit(fit)
  grid <- expand.grid(
    n = sort(unique(as.numeric(n))),
    sampling_rate = sort(unique(as.numeric(sampling_rate)))
  )
  if (!nrow(grid) ||
      any(!is.finite(grid$n) | grid$n <= 0) ||
      any(!is.finite(grid$sampling_rate) | grid$sampling_rate <= 0)) {
    stop("n and sampling_rate must contain positive finite values.", call. = FALSE)
  }
  states <- lapply(seq_len(nrow(grid)), function(i) {
    scscale_spike_state(
      fit,
      n = grid$n[[i]],
      sampling_rate = grid$sampling_rate[[i]],
      eps = eps
    )
  })
  grid$U <- vapply(states, `[[`, numeric(1), "U")
  grid$c_X <- vapply(states, `[[`, numeric(1), "c_X")
  grid$c_Y <- vapply(states, `[[`, numeric(1), "c_Y")
  grid$I_theory <- vapply(states, `[[`, numeric(1), "I_theory")
  grid$I_infinity <- vapply(states, `[[`, numeric(1), "I_infinity")
  grid$effective_rank <- vapply(states, `[[`, integer(1), "effective_rank")
  attr(grid, "states") <- states
  grid
}

scscale_cell_scaling <- function(fit, n) {
  scscale_check_spike_fit(fit)
  scscale_spike_grid(fit, n = n, sampling_rate = 1)
}

scscale_umi_scaling <- function(fit, sampling_rate = NULL, U = NULL) {
  scscale_check_spike_fit(fit)
  if (!is.null(sampling_rate) && !is.null(U))
    stop("Provide only one of sampling_rate or U.", call. = FALSE)
  if (is.null(sampling_rate) && is.null(U)) sampling_rate <- fit$umi$sampling_rates
  else if (!is.null(U)) sampling_rate <- as.numeric(U) / fit$reference$median_umi_per_cell_X
  scscale_spike_grid(fit, n = fit$reference$n, sampling_rate = sampling_rate)
}

print.scscale_spike_fit <- function(x, ...) {
  cat("scScale calibrated spike model\n")
  cat("  cells: ", x$reference$n, "\n", sep = "")
  cat("  X features: ", x$reference$p_X, "  rank: ", x$x$rank, "\n", sep = "")
  cat("  Y features: ", x$reference$p_Y, "  rank: ", x$y$rank, "\n", sep = "")
  cat(
    "  UMI rates: ",
    paste(signif(x$umi$sampling_rates, 3), collapse = ", "),
    "\n",
    sep = ""
  )
  cat("  reference MI: ", signif(x$reference_state$I_theory, 5), "\n", sep = "")
  cat("  shared I_infinity: ", signif(x$I_infinity, 5), "\n", sep = "")
  invisible(x)
}
