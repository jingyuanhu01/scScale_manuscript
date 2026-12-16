scscale_effective_signal <- function(q_linear, n, d) {
  q_linear <- as.numeric(q_linear)
  n <- as.numeric(n)
  d <- as.numeric(d)
  if (!length(q_linear) || !length(n) || length(d) != 1L ||
      any(!is.finite(q_linear)) ||
      any(!is.finite(n) | n <= 0) ||
      !is.finite(d) || d <= 0) {
    stop("q_linear must be finite, n and d must be positive, and d must be scalar.", call. = FALSE)
  }
  length_out <- max(length(q_linear), length(n))
  if (length_out %% length(q_linear) != 0L || length_out %% length(n) != 0L) {
    stop("q_linear and n must have compatible lengths.", call. = FALSE)
  }
  q_linear <- rep(q_linear, length.out = length_out)
  n <- rep(n, length.out = length_out)
  q_floor <- sqrt(d / n)
  # Shifted softplus floor. The fixed width q_floor makes the construction
  # parameter-free, monotone, strictly above sqrt(d / n), and asymptotically
  # linear when q_linear is large.
  scaled <- (q_linear - q_floor) / q_floor
  softplus <- pmax(scaled, 0) + log1p(exp(-abs(scaled)))
  q_floor + q_floor * softplus
}

scscale_effective_recoverability <- function(q, n, d) {
  q <- scscale_effective_signal(q, n = n, d = d)
  n <- rep(as.numeric(n), length.out = length(q))
  theta <- (q^2 - d / n) / (q * (q + 1))
  pmin(pmax(theta, 0), 1)
}

scscale_effective_mi <- function(
  n,
  U,
  d,
  I_infinity,
  C,
  theta_Y,
  a,
  b
) {
  parameters <- list(
    d = d,
    I_infinity = I_infinity,
    C = C,
    theta_Y = theta_Y,
    a = a,
    b = b
  )
  if (any(vapply(parameters, length, integer(1)) != 1L)) {
    stop("d and all model parameters must be scalars.", call. = FALSE)
  }
  values <- unlist(parameters, use.names = FALSE)
  if (any(!is.finite(values)) ||
      d <= 0 || C <= 0 || theta_Y <= 0 || theta_Y >= 1 ||
      a < 0 || b <= 0) {
    stop(
      "Require d > 0, C > 0, theta_Y in (0, 1), a >= 0, and b > 0.",
      call. = FALSE
    )
  }
  n <- as.numeric(n)
  U <- as.numeric(U)
  if (!length(n) || any(!is.finite(n) | n <= 0) ||
      !length(U) || any(!is.finite(U) | U < 0)) {
    stop("n must be positive and U must be nonnegative.", call. = FALSE)
  }
  length_out <- max(length(n), length(U))
  if (length_out %% length(n) != 0L || length_out %% length(U) != 0L) {
    stop("n and U must have compatible lengths.", call. = FALSE)
  }
  n <- rep(n, length.out = length_out)
  U <- rep(U, length.out = length_out)
  q <- a + b * U
  theta_X <- scscale_effective_recoverability(q, n = n, d = d)
  I_infinity - C * log((1 - theta_X * theta_Y) / (1 - theta_Y))
}

scscale_effective_profile_linear <- function(
  y, g, w, ceiling_min, ceiling_max = Inf, g_zero = NULL
) {
  C_min <- 1e-12
  if (length(y) != length(g) || length(y) != length(w) ||
      any(!is.finite(y) | !is.finite(g) | !is.finite(w) | w <= 0)) {
    return(NULL)
  }
  if (diff(range(g)) <= sqrt(.Machine$double.eps)) return(NULL)

  w_sum <- sum(w)
  y_bar <- sum(w * y) / w_sum
  g_bar <- sum(w * g) / w_sum
  g_centered_ss <- sum(w * (g - g_bar)^2)
  if (!is.finite(g_centered_ss) || g_centered_ss <= 0) return(NULL)

  C_free <- -sum(w * (g - g_bar) * (y - y_bar)) / g_centered_ss
  I_free <- y_bar + C_free * g_bar

  evaluate <- function(I_infinity, C) {
    fitted <- I_infinity - C * g
    list(
      I_infinity = I_infinity,
      C = C,
      fitted = fitted,
      objective = sum(w * (y - fitted)^2)
    )
  }

  solutions <- list()
  feasible <- function(I_infinity, C) {
    is.finite(I_infinity) && is.finite(C) && C >= C_min &&
      I_infinity >= ceiling_min && I_infinity <= ceiling_max &&
      (is.null(g_zero) || I_infinity - C * g_zero >= -1e-12)
  }
  if (is.finite(C_free) && C_free >= C_min &&
      feasible(I_free, C_free)) {
    solutions[[length(solutions) + 1L]] <- evaluate(I_free, C_free)
  }

  g_ss <- sum(w * g^2)
  C_ceiling <- if (g_ss > 0) {
    sum(w * g * (ceiling_min - y)) / g_ss
  } else {
    0
  }
  C_ceiling <- max(C_ceiling, C_min)
  if (!is.null(g_zero) && g_zero > 0) {
    C_ceiling <- min(C_ceiling, ceiling_min / g_zero)
  }
  if (feasible(ceiling_min, C_ceiling)) {
    solutions[[length(solutions) + 1L]] <- evaluate(ceiling_min, C_ceiling)
  }

  # Active upper boundary I_infinity = ceiling_max.
  if (is.finite(ceiling_max)) {
    C_upper <- if (g_ss > 0) {
      sum(w * g * (ceiling_max - y)) / g_ss
    } else {
      C_min
    }
    C_upper <- max(C_upper, C_min)
    if (!is.null(g_zero) && g_zero > 0) {
      C_upper <- min(C_upper, ceiling_max / g_zero)
    }
    if (feasible(ceiling_max, C_upper)) {
      solutions[[length(solutions) + 1L]] <- evaluate(ceiling_max, C_upper)
    }
  }
  I_at_C_min <- max(ceiling_min, y_bar + C_min * g_bar)
  if (!is.null(g_zero)) I_at_C_min <- max(I_at_C_min, C_min * g_zero)
  if (feasible(I_at_C_min, C_min)) {
    solutions[[length(solutions) + 1L]] <- evaluate(I_at_C_min, C_min)
  }

  # Active physical boundary I(0) = I_infinity - C * g_zero = 0.
  if (!is.null(g_zero) && is.finite(g_zero) && g_zero > 0) {
    h <- g_zero - g
    h_ss <- sum(w * h^2)
    if (h_ss > 0) {
      C_zero <- max(sum(w * h * y) / h_ss, ceiling_min / g_zero, C_min)
      if (is.finite(ceiling_max)) C_zero <- min(C_zero, ceiling_max / g_zero)
      I_zero <- C_zero * g_zero
      if (feasible(I_zero, C_zero)) {
        solutions[[length(solutions) + 1L]] <- evaluate(I_zero, C_zero)
      }
    }
  }

  objectives <- vapply(solutions, function(x) x[["objective"]], numeric(1))
  solutions[[which.min(objectives)]]
}

scscale_effective_summarize_umi <- function(data, U_col, mi_col, weighting) {
  if (!is.data.frame(data)) data <- as.data.frame(data)
  missing <- setdiff(c(U_col, mi_col), names(data))
  if (length(missing)) {
    stop("data is missing required columns: ", paste(missing, collapse = ", "), call. = FALSE)
  }
  U <- as.numeric(data[[U_col]])
  mi <- as.numeric(data[[mi_col]])
  keep <- is.finite(U) & U >= 0 & is.finite(mi)
  U <- U[keep]
  mi <- mi[keep]
  if (!length(U)) stop("No complete UMI and MI observations remain.", call. = FALSE)

  levels <- sort(unique(U))
  rows <- lapply(levels, function(level) {
    values <- mi[U == level]
    data.frame(
      U = level,
      I_mean = mean(values),
      I_variance = if (length(values) > 1L) stats::var(values) / length(values) else NA_real_,
      n_replicates = length(values)
    )
  })
  out <- do.call(rbind, rows)
  if (nrow(out) < 5L) {
    stop("At least five distinct UMI levels are required.", call. = FALSE)
  }

  if (weighting == "inverse_variance" &&
      all(is.finite(out$I_variance)) &&
      any(out$I_variance > 0)) {
    positive <- out$I_variance[out$I_variance > 0]
    variance_floor <- max(stats::median(positive) * 0.05, .Machine$double.eps)
    out$weight <- 1 / pmax(out$I_variance, variance_floor)
    out$weight <- out$weight / mean(out$weight)
    attr(out, "weighting") <- "inverse_variance"
    attr(out, "variance_floor") <- variance_floor
  } else {
    out$weight <- 1
    attr(out, "weighting") <- "equal"
    attr(out, "variance_floor") <- NA_real_
  }
  out
}

scscale_effective_fit <- function(
  data,
  d = NULL,
  n_reference = NULL,
  U_reference = NULL,
  U_col = "U",
  mi_col = "I_empirical",
  weighting = c("inverse_variance", "equal"),
  start = NULL,
  n_starts = 1L,
  seed = 1,
  I_infinity_max_factor = 2,
  control = list(maxit = 5000)
) {
  representation_metadata <- if (
    inherits(data, "scscale_representation_mi_grid")
  ) attr(data, "representation_metadata") else NULL
  if (!is.null(representation_metadata)) {
    if (is.null(d)) d <- representation_metadata$d
    if (is.null(n_reference)) {
      n_reference <- representation_metadata$n_reference
    }
    if (is.null(U_reference)) {
      U_reference <- representation_metadata$U_reference
    }
    use_rows <- data$calibration_axis %in% c("umi", "both")
    data <- data[use_rows, , drop = FALSE]
  }
  weighting <- match.arg(weighting)
  d <- as.numeric(d)
  n_reference <- as.numeric(n_reference)
  if (length(d) != 1L || !is.finite(d) || d <= 0 ||
      length(n_reference) != 1L || !is.finite(n_reference) || n_reference <= 0) {
    stop("d and n_reference must be positive finite scalars.", call. = FALSE)
  }
  if (length(n_starts) != 1L || !is.finite(n_starts) ||
      n_starts < 1L || n_starts != as.integer(n_starts)) {
    stop("n_starts must be a positive integer.", call. = FALSE)
  }
  n_starts <- as.integer(n_starts)
  I_infinity_max_factor <- as.numeric(I_infinity_max_factor)
  if (length(I_infinity_max_factor) != 1L ||
      is.na(I_infinity_max_factor) || I_infinity_max_factor < 1) {
    stop("I_infinity_max_factor must be at least 1 or Inf.", call. = FALSE)
  }

  calibration <- scscale_effective_summarize_umi(
    data,
    U_col = U_col,
    mi_col = mi_col,
    weighting = weighting
  )
  weighting_used <- attr(calibration, "weighting")
  variance_floor <- attr(calibration, "variance_floor")
  U <- calibration$U
  y <- calibration$I_mean
  w <- calibration$weight
  U_scale <- max(U)
  if (!is.finite(U_scale) || U_scale <= 0) {
    stop("At least one positive UMI level is required.", call. = FALSE)
  }
  if (is.null(U_reference)) U_reference <- U_scale
  U_reference <- as.numeric(U_reference)
  if (length(U_reference) != 1L ||
      !is.finite(U_reference) || U_reference < 0) {
    stop("U_reference must be one nonnegative finite value.", call. = FALSE)
  }

  c_reference <- d / n_reference
  q_reference_start <- max(1, 1.5 * sqrt(c_reference))
  defaults <- list(
    theta_Y = 0.5,
    a = max(0.1 * q_reference_start, 1e-6),
    b = max(0.9 * q_reference_start / U_scale, 1e-8)
  )
  start <- utils::modifyList(defaults, start %||% list())
  if (!is.finite(start$theta_Y) || start$theta_Y <= 0 || start$theta_Y >= 1 ||
      !is.finite(start$a) || start$a < 0 ||
      !is.finite(start$b) || start$b <= 0) {
    stop("start must have theta_Y in (0, 1), a >= 0, and b > 0.", call. = FALSE)
  }

  pack <- function(theta_Y, a, b) {
    c(
      stats::qlogis(theta_Y),
      log(max(a, 1e-12)),
      log(b * U_scale)
    )
  }
  unpack <- function(par) {
    if (length(par) != 3L || any(!is.finite(par))) return(NULL)
    theta_Y <- stats::plogis(par[[1]])
    a <- exp(pmin(pmax(par[[2]], -30), 30))
    slope_scaled <- exp(pmin(pmax(par[[3]], -30), 30))
    list(theta_Y = theta_Y, a = a, b = slope_scaled / U_scale)
  }

  ceiling_min <- max(y)
  ceiling_max <- I_infinity_max_factor * ceiling_min
  evaluate <- function(par, details = FALSE) {
    shape <- unpack(par)
    if (is.null(shape) || shape$theta_Y <= 1e-8 ||
        shape$theta_Y >= 1 - 1e-8) {
      return(if (details) NULL else .Machine$double.xmax / 100)
    }
    q_linear <- shape$a + shape$b * U
    q <- scscale_effective_signal(q_linear, n = n_reference, d = d)
    theta_X <- scscale_effective_recoverability(q_linear, n = n_reference, d = d)
    g <- log((1 - theta_X * shape$theta_Y) / (1 - shape$theta_Y))
    q_linear_zero <- shape$a
    theta_X_zero <- scscale_effective_recoverability(
      q_linear_zero,
      n = n_reference,
      d = d
    )
    g_zero <- log(
      (1 - theta_X_zero * shape$theta_Y) / (1 - shape$theta_Y)
    )
    linear <- scscale_effective_profile_linear(
      y, g, w, ceiling_min, ceiling_max = ceiling_max, g_zero = g_zero
    )
    if (is.null(linear) || !is.finite(linear$objective)) {
      return(if (details) NULL else .Machine$double.xmax / 100)
    }
    if (!details) return(linear$objective)
    c(shape, list(q_linear = q_linear, q = q, theta_X = theta_X, g = g, linear = linear))
  }

  par0 <- pack(start$theta_Y, start$a, start$b)
  starts <- list(par0)
  if (n_starts > 1L) {
    set.seed(seed)
    for (i in seq_len(n_starts - 1L)) {
      starts[[length(starts) + 1L]] <- par0 + stats::rnorm(3, sd = c(1, 1.5, 1.5))
    }
  }
  optimizations <- lapply(starts, function(initial) {
    stats::optim(initial, evaluate, method = "Nelder-Mead", control = control)
  })
  values <- vapply(optimizations, function(x) x[["value"]], numeric(1))
  best_index <- which.min(values)
  optimization <- optimizations[[best_index]]
  fit_details <- evaluate(optimization$par, details = TRUE)
  if (is.null(fit_details)) {
    stop("Effective scaling optimization did not produce a finite fit.", call. = FALSE)
  }

  coefficients <- c(
    I_infinity = fit_details$linear$I_infinity,
    C = fit_details$linear$C,
    theta_Y = fit_details$theta_Y,
    a = fit_details$a,
    b = fit_details$b
  )
  ceiling_tolerance <- 1e-6 * max(1, ceiling_max)
  I_infinity_boundary <- if (
    is.finite(ceiling_max) &&
      abs(coefficients[["I_infinity"]] - ceiling_max) <= ceiling_tolerance
  ) "upper" else if (
    abs(coefficients[["I_infinity"]] - ceiling_min) <=
      1e-6 * max(1, ceiling_min)
  ) "lower" else "none"
  I_infinity_identified <- I_infinity_boundary != "upper"
  calibration$q_linear <- fit_details$q_linear
  calibration$q <- fit_details$q
  calibration$theta_X <- fit_details$theta_X
  calibration$I_fitted <- fit_details$linear$fitted
  calibration$residual <- calibration$I_mean - calibration$I_fitted
  residual <- calibration$residual
  metrics <- data.frame(
    n_levels = nrow(calibration),
    rss = sum(residual^2),
    weighted_rss = fit_details$linear$objective,
    rmse = sqrt(mean(residual^2)),
    mae = mean(abs(residual))
  )

  out <- list(
    coefficients = coefficients,
    d = d,
    n_reference = n_reference,
    U_reference = U_reference,
    U_scale = U_scale,
    I_infinity_max_factor = I_infinity_max_factor,
    I_infinity_bounds = c(lower = ceiling_min, upper = ceiling_max),
    I_infinity_identified = I_infinity_identified,
    I_infinity_boundary = I_infinity_boundary,
    calibration = calibration,
    weighting = weighting_used %||% weighting,
    variance_floor = variance_floor,
    metrics = metrics,
    optimization = list(
      convergence = optimization$convergence,
      message = optimization$message,
      value = optimization$value,
      counts = optimization$counts,
      n_starts = n_starts,
      selected_start = best_index
    ),
    call = match.call()
  )
  class(out) <- "scscale_effective_fit"
  if (!I_infinity_identified) {
    warning(
      sprintf(
        "I_infinity is not identified over the observed UMI range; the estimate reached the configured ceiling of %g x maximum empirical MI (%g).",
        I_infinity_max_factor,
        ceiling_max
      ),
      call. = FALSE
    )
  }
  out
}
