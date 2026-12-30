points <- read.csv("pretraining_cell_mi_points_all_methods.csv")
methods <- c("pca", "scgpt", "geneformer", "scvi")
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
points$target[points$target == "Cell type"] <- "CellType"
if (nrow(points) != 4L * 4L * 14L * 3L || any(!is.finite(points$I_heldout)) ||
    !setequal(unique(points$target), target_order)) stop("Invalid combined MI point bank")

expected_keys <- expand.grid(method=methods, target=target_order,
  pretraining_cells=c(2220L,4440L,8880L,17760L,35520L,71040L,142080L,222000L,444000L,888000L,1600000L,3200000L,6400000L,12800000L),
  sampling_seed=0:2, stringsAsFactors=FALSE)
key <- function(d) do.call(paste, c(d[,c("method","target","pretraining_cells","sampling_seed")], sep="|"))
if (anyDuplicated(key(points)) || !setequal(key(points),key(expected_keys))) stop("Incomplete expanded point grid")

# S19A. refit.R loads the bundled scScale source for offline reproduction.
# Standalone use in a directory containing the input CSV uses installed scScale.
if (!exists("scscale_empirical_fit", mode="function")) {
  scscale_empirical_fit <- scScale::scscale_empirical_fit
}
grid <- exp(seq(log(min(points$pretraining_cells)), log(max(points$pretraining_cells)), length.out=400L))
fits <- list()
for (m in methods) for (t in target_order) {
  z <- points[points$method == m & points$target == t, ]
  f <- scscale_empirical_fit(z, axis="cell", x_col="pretraining_cells", mi_col="I_heldout", weighting="equal")
  cf <- coef(f)
  y <- predict(f, grid)
  stopifnot(f$diagnostics$convergence == 0, nrow(f$calibration)==14,
            all(f$calibration$n_replicates==3), all(is.finite(y)), all(diff(y)>=0),
            isTRUE(all.equal(y, unname(cf["I_infinity"] - cf["C"]*log1p(cf["B"]/grid)))))
  fits[[paste(m,t)]] <- list(method=m, target=t, model=f, values=y)
}
combine_cells <- function(fun) do.call(rbind, lapply(fits, function(o)
  data.frame(method=o$method, target=o$target, fun(o))))
parameters <- combine_cells(function(o) {
  f <- o$model
  data.frame(as.list(coef(f)), f$metrics, B_boundary=f$diagnostics$B_boundary, weighting=f$weighting)
})
curves <- combine_cells(function(o) data.frame(pretraining_cells=grid,I_fitted=o$values))
write.csv(parameters, "pretraining_cell_scaling_parameters.csv", row.names=FALSE)
write.csv(curves, "pretraining_cell_scaling_curves.csv", row.names=FALSE)
write.csv(combine_cells(function(o) o$model$calibration), "pretraining_cell_mi_summary_all_methods.csv", row.names=FALSE)
