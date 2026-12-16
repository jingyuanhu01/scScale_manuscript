scscale_low_rank_mi <- function(theta_X, theta_Y, P = NULL, eps = 1e-12) {
  m <- min(length(theta_X), length(theta_Y))
  if (is.null(P)) {
    if (m < 1L) {
      return(list(mi = 0, I_theory = 0, sigma = numeric(0), gamma = numeric(0), r_X = 0L, r_Y = 0L))
    }
    gamma <- pmin(pmax(theta_X[seq_len(m)] * theta_Y[seq_len(m)], 0), 1 - eps)
    mi <- -0.5 * sum(log1p(-gamma))
    return(list(mi = mi, I_theory = mi, sigma = sqrt(gamma), gamma = gamma, r_X = m, r_Y = m))
  }

  P <- as_dense_matrix(P)
  r_X <- min(length(theta_X), nrow(P))
  r_Y <- min(length(theta_Y), ncol(P))
  if (r_X < 1L || r_Y < 1L) {
    return(list(mi = 0, I_theory = 0, sigma = numeric(0), gamma = numeric(0), r_X = r_X, r_Y = r_Y))
  }
  theta_X <- pmin(pmax(theta_X[seq_len(r_X)], 0), 1 - eps)
  theta_Y <- pmin(pmax(theta_Y[seq_len(r_Y)], 0), 1 - eps)
  M <- sweep(P[seq_len(r_X), seq_len(r_Y), drop = FALSE], 1, sqrt(theta_X), "*")
  M <- sweep(M, 2, sqrt(theta_Y), "*")
  sigma <- svd(M, nu = 0, nv = 0)$d
  gamma <- pmin(pmax(sigma^2, 0), 1 - eps)
  mi <- -0.5 * sum(log1p(-gamma))
  list(mi = mi, I_theory = mi, sigma = sigma, gamma = gamma, r_X = r_X, r_Y = r_Y, P = P[seq_len(r_X), seq_len(r_Y), drop = FALSE])
}
