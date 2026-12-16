scscale_spike_calibrate <- function(calibration, level_col = "fraction",
  through_origin = FALSE) {
  required <- c("component", "U", "q_X", level_col)
  if (!is.data.frame(calibration) || !all(required %in% names(calibration)) ||
      anyNA(calibration[,required]) || any(!is.finite(calibration$U)) ||
      any(!is.finite(calibration$q_X)) || any(calibration$U < 0))
    stop("Supply component, U, q_X and finite depth-group observations.", call. = FALSE)
  rows <- lapply(split(calibration,calibration$component),function(z) {
    means <- stats::aggregate(z[,c("U","q_X")],list(level=z[[level_col]]),mean)
    if (length(unique(means$U)) < 2) stop("At least two distinct depths per component are required.", call. = FALSE)
    fit <- stats::lm(if (through_origin) q_X ~ 0 + U else q_X ~ U, data=means)
    cf <- stats::coef(fit)
    data.frame(component=z$component[1],q_intercept_a=if(through_origin) 0 else unname(cf[1]),
      q_slope_b=unname(cf["U"]),q_r_squared=scscale_r_squared(means$q_X,stats::fitted(fit)),n_depths=nrow(means))
  })
  out <- do.call(rbind,rows); rownames(out) <- NULL
  out[order(out$component),]
}
