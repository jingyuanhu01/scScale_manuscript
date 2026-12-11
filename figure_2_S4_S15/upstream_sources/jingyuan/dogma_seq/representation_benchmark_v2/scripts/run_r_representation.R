#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 4)
method <- args[[1]]
input <- args[[2]]
output <- args[[3]]
seed <- as.integer(args[[4]])
set.seed(seed)
suppressPackageStartupMessages(library(Matrix))
x <- readMM(input)

if (method == "glmpca") {
  suppressPackageStartupMessages(library(glmpca))
  # glmpca's single-cell convention is genes x cells; its factors then have
  # one row per cell, matching the common representation output contract.
  # Memoized minibatches are the package-supported sparse path and avoid the
  # numerical collapse seen when the full sparse matrix was coerced to dense.
  fit <- glmpca(t(x), L = 50, fam = "poi", minibatch = "memoized",
                ctl = list(maxIter = 500, minIter = 50, batch_size = 1000,
                           verbose = FALSE))
  latent <- fit$factors
} else if (method == "zinbwave") {
  suppressPackageStartupMessages(library(SingleCellExperiment))
  suppressPackageStartupMessages(library(zinbwave))
  counts <- as(t(x), "dgCMatrix")
  sce <- SingleCellExperiment(assays = list(counts = counts))
  # The ZINB-WaVE vignette recommends epsilon=1e12 for general-purpose
  # representations and explicitly supports MulticoreParam for large fits.
  fit <- zinbwave(sce, K = 50, epsilon = 1e12, observationalWeights = FALSE,
                  BPPARAM = BiocParallel::MulticoreParam(workers = 8), verbose = FALSE)
  latent <- reducedDim(fit, "zinbwave")
} else if (method == "scdha") {
  suppressPackageStartupMessages(library(scDHA))
  fit <- scDHA(x, k = 50, sparse = TRUE, ncores = 8L, gen_fil = TRUE,
               do.clus = FALSE, seed = seed)
  candidates <- c("all.latent", "latent", "z", "data", "sc")
  key <- candidates[candidates %in% names(fit)][1]
  if (is.na(key)) stop(paste("Cannot find scDHA latent field; fields:", paste(names(fit), collapse=",")))
  latent <- fit[[key]]
  # scDHA 1.2.2 returns `all.latent` as one numeric vector per cell rather
  # than as a rectangular matrix. Normalize that official result to the
  # benchmark's cells-by-components contract before serializing it.
  if (is.list(latent)) {
    to_cell_matrix <- function(value) {
      value <- as.matrix(value)
      if (nrow(value) == nrow(x)) return(value)
      if (ncol(value) == nrow(x)) return(t(value))
      flat <- as.numeric(value)
      if (length(flat) %% nrow(x) != 0L) {
        stop(paste("scDHA ensemble member cannot be aligned to", nrow(x), "cells"))
      }
      matrix(flat, nrow = nrow(x))
    }
    # Retain the complete official ensemble representation by concatenating
    # its component matrices along the latent-feature axis.
    latent <- do.call(cbind, lapply(latent, to_cell_matrix))
  }
} else stop(paste("unsupported method", method))

latent <- as.matrix(latent)
if (nrow(latent) != nrow(x) && ncol(latent) == nrow(x)) latent <- t(latent)
write.table(latent, file = output, sep = "\t", row.names = FALSE,
            col.names = FALSE, quote = FALSE)
