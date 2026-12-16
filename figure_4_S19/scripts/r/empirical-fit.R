scscale_r_squared <- function(y, fitted) {
  sst <- sum((y - mean(y))^2)
  tolerance <- 1e-12 * length(y) * max(1, max(abs(y)))^2
  if (sst <= tolerance) NA_real_ else 1 - sum((y - fitted)^2) / sst
}

scscale_empirical_fit <- function(data, axis = c("umi", "cell"),
  x_col = NULL, mi_col = "I_empirical", level_col = NULL,
  d = NULL, n_reference = NULL, weighting = NULL,
  n_starts = NULL, seed = 1, B_bounds = c(1e-12, 1e12), ...) {
  axis <- match.arg(axis)
  if (is.null(x_col)) x_col <- if (axis == "umi") "U" else "n"
  data <- as.data.frame(data)
  required <- c(x_col, mi_col, level_col)
  if (!all(required %in% names(data))) stop("Missing input columns.", call. = FALSE)
  x <- data[[x_col]]; y <- data[[mi_col]]
  if (!is.numeric(x) || !is.numeric(y) || !length(x) ||
      any(!is.finite(x)) || any(!is.finite(y)) ||
      any(x < if (axis == "umi") 0 else .Machine$double.xmin))
    stop("Supply finite numeric observations and valid axis values.", call. = FALSE)
  if (!is.null(level_col) && anyNA(data[[level_col]])) stop("Missing level labels.", call. = FALSE)
  if (is.null(weighting)) weighting <- "inverse_variance"
  weighting <- match.arg(weighting, c("inverse_variance", "equal"))
  levels <- sort(unique(x))
  minimum <- if (axis == "umi") 5L else 3L
  if (length(levels) < minimum) stop("Too few distinct axis levels.", call. = FALSE)
  calibration <- do.call(rbind, lapply(levels, function(v) {
    yy <- y[x == v]
    data.frame(x = v, I_mean = mean(yy), I_variance = if (length(yy) > 1) stats::var(yy)/length(yy) else NA_real_, n_replicates = length(yy))
  }))
  calibration$weight <- 1
  used <- "equal"; variance_floor <- NA_real_
  if (weighting == "inverse_variance" && all(is.finite(calibration$I_variance)) && any(calibration$I_variance > 0)) {
    variance_floor <- max(stats::median(calibration$I_variance[calibration$I_variance > 0]) * .05, .Machine$double.eps)
    calibration$weight <- 1 / pmax(calibration$I_variance, variance_floor)
    calibration$weight <- calibration$weight / mean(calibration$weight)
    used <- "inverse_variance"
  }
  engine <- NULL; diagnostics <- list()
  if (axis == "umi") {
    if (is.null(n_starts)) n_starts <- 30L
    engine <- scscale_effective_fit(data, d = d, n_reference = n_reference,
      U_col = x_col, mi_col = mi_col, weighting = weighting,
      n_starts = n_starts, seed = seed, ...)
    coefficients <- engine$coefficients
    diagnostics <- list(convergence = engine$optimization$convergence,
      asymptote_boundary = engine$I_infinity_boundary,
      asymptote_identified = engine$I_infinity_identified)
  } else {
    if (length(list(...))) stop("Unused arguments for cell fitting.", call. = FALSE)
    if (length(B_bounds) != 2L || any(!is.finite(B_bounds)) || B_bounds[1] <= 0 || B_bounds[2] <= B_bounds[1])
      stop("B_bounds must be two increasing positive values.", call. = FALSE)
    n <- calibration$x; yy <- calibration$I_mean; w <- calibration$weight
    profile <- function(logB, details = FALSE) {
      B <- exp(logB); g <- log1p(B/n); h <- g/max(g)
      hb <- stats::weighted.mean(h,w); yb <- stats::weighted.mean(yy,w)
      D <- max(0,-sum(w*(h-hb)*(yy-yb))/sum(w*(h-hb)^2))
      ceiling <- yb+D*hb; predicted <- ceiling-D*h
      objective <- sum(w*(yy-predicted)^2)
      if (!details) return(objective)
      list(coefficients = c(I_infinity = ceiling, C = D/max(g), B = B),
        objective = objective, logB = logB)
    }
    grid <- seq(log(B_bounds[1]), log(B_bounds[2]), length.out = 401)
    values <- vapply(grid, profile, numeric(1))
    ii <- which(values[2:400] <= values[1:399] & values[2:400] <= values[3:401])+1L
    candidates <- c(grid[c(1,401,which.min(values))], vapply(ii, function(i)
      stats::optimize(profile,c(grid[i-1],grid[i+1]),tol=1e-10)$minimum,numeric(1)))
    engine <- profile(candidates[which.min(vapply(candidates,profile,numeric(1)))],TRUE)
    coefficients <- engine$coefficients
    boundary <- if (engine$logB < grid[1]+.01) "lower" else if (engine$logB > grid[401]-.01) "upper" else "none"
    diagnostics <- list(convergence = 0L, B_boundary = boundary,
      inverse_n_limit_relative_gap = (profile(grid[1])-engine$objective)/max(sum(w*(yy-stats::weighted.mean(yy,w))^2),1e-20),
      profile = data.frame(B = exp(grid), weighted_SSE = values))
  }
  out <- structure(list(axis = axis, coefficients = coefficients, x_col = x_col,
    n_reference = n_reference, d = d, weighting = used, variance_floor = variance_floor,
    diagnostics = diagnostics, engine = engine, call = match.call()), class = "scscale_empirical_fit")
  calibration$I_fitted <- stats::predict(out, calibration$x)
  calibration$residual <- calibration$I_mean-calibration$I_fitted
  out$calibration <- calibration
  # Scoring may group noisy measured U by the planned thinning rate, as in Figure 2.
  group <- if (is.null(level_col)) x else data[[level_col]]
  scoring <- do.call(rbind,lapply(split(seq_along(x),group),function(i)
    data.frame(x=mean(x[i]), I_mean=mean(y[i]))))
  scoring$I_fitted <- stats::predict(out,scoring$x)
  out$scoring <- scoring
  out$metrics <- data.frame(r_squared = scscale_r_squared(scoring$I_mean,scoring$I_fitted),
    rmse = sqrt(mean((scoring$I_mean-scoring$I_fitted)^2)), n_levels = nrow(scoring),
    replicate_r_squared = scscale_r_squared(y,stats::predict(out,x)),
    weighted_rss = sum(calibration$weight*calibration$residual^2))
  out
}

predict.scscale_empirical_fit <- function(object, newdata, ...) {
  x <- if (is.data.frame(newdata)) newdata[[object$x_col]] else newdata
  if (!is.numeric(x) || !length(x) || any(!is.finite(x)) ||
      any(x < if (object$axis == "umi") 0 else .Machine$double.xmin))
    stop("Supply valid numeric prediction values or the fitted axis column.", call. = FALSE)
  cf <- as.list(object$coefficients)
  unname(switch(object$axis,
    umi = do.call(scscale_effective_mi, c(list(n=object$n_reference,U=x,d=object$d),cf)),
    cell = cf$I_infinity-cf$C*log1p(cf$B/x)))
}

coef.scscale_empirical_fit <- function(object, ...) object$coefficients

print.scscale_empirical_fit <- function(x, ...) {
  cat("Independent", x$axis, "empirical scScale fit\n")
  print(x$coefficients); print(x$metrics)
  invisible(x)
}
