#!/usr/bin/env Rscript

# Build fixed DOGMA targets for the multi-task scaling analysis. ATAC peaks
# from control and stimulated samples are aggregated into shared 5-kb genomic
# bins before standard TF-IDF/LSI; LSI dimension 1 is dropped.
suppressPackageStartupMessages({
  library(Matrix)
  library(irlba)
})

root <- "@ROOT@"
pipeline <- file.path(root, "work/dogma_seq/pca_scaling_pipeline")
data_dir <- file.path(root, "work/dogma_seq/data/processed")
base_dir <- file.path(root, "work/dogma_seq/outputs/log_grid_n500_u25/base")
output_dir <- file.path(pipeline, "outputs/04_task_targets")
common_file <- file.path(pipeline, "outputs/03_umi_scaling/03_common_cells.txt")
target_file <- file.path(output_dir, "04_task_targets.rds")
bin_width <- 5000L
atac_rank <- 12L
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

read_lines_gz <- function(path) {
  connection <- gzfile(path, open = "rt")
  on.exit(close(connection))
  readLines(connection)
}

read_feature_table <- function(prefix) {
  read.delim(
    gzfile(file.path(data_dir, paste0(prefix, "_features.tsv.gz"))),
    header = FALSE,
    col.names = c("feature_id", "feature_name", "feature_type", "chrom", "start", "end"),
    colClasses = "character",
    check.names = FALSE
  )
}

bin_labels <- function(features) {
  start <- suppressWarnings(as.numeric(features$start))
  if (anyNA(start) || any(!nzchar(features$chrom))) stop("Invalid ATAC coordinates")
  paste(features$chrom, floor(start / bin_width), sep = ":")
}

common_cells <- readLines(common_file)
stopifnot(length(common_cells)==21524L, !anyDuplicated(common_cells))
split_dir <- file.path(pipeline, "outputs/06_heldout_cell_scaling")
dir.create(split_dir, recursive=TRUE, showWarnings=FALSE)
set.seed(20260811L)
ids <- sample.int(length(common_cells))
writeLines(common_cells[ids[1:5000]],file.path(split_dir,"06_evaluation_cells.txt"))
writeLines(common_cells[ids[-(1:5000)]],file.path(split_dir,"06_training_pool_cells.txt"))
metadata <- read.csv(
  file.path(base_dir, "metadata.csv.gz"),
  row.names = 1L,
  check.names = FALSE
)
if (anyNA(match(common_cells, rownames(metadata)))) stop("Common cells are absent from metadata")
metadata <- metadata[common_cells, , drop = FALSE]
if (anyNA(metadata$cell_type) || anyNA(metadata$condition)) stop("Missing task labels")

sample_spec <- data.frame(
  sample = c("DIG_CTRL", "DIG_STIM"),
  prefix = c(
    "GSM5065531_DIG_CTRL_GExp_ATAC_filtered",
    "GSM5065534_DIG_STIM_GExp_ATAC_filtered"
  ),
  stringsAsFactors = FALSE
)
feature_tables <- lapply(sample_spec$prefix, read_feature_table)
peak_rows <- lapply(feature_tables, function(x) which(x$feature_type == "Peaks"))
sample_bins <- Map(
  function(features, index) bin_labels(features[index, , drop = FALSE]),
  feature_tables,
  peak_rows
)
shared_bins <- sort(unique(unlist(sample_bins, use.names = FALSE)))

read_binned_atac <- function(index) {
  sample <- sample_spec$sample[[index]]
  prefix <- sample_spec$prefix[[index]]
  barcodes <- read_lines_gz(file.path(data_dir, paste0(prefix, "_barcodes.tsv.gz")))
  connection <- gzfile(file.path(data_dir, paste0(prefix, "_matrix.mtx.gz")), open = "rt")
  on.exit(close(connection))
  counts <- as(readMM(connection), "CsparseMatrix")
  features <- feature_tables[[index]]
  if (nrow(counts) == length(barcodes)) counts <- t(counts)
  if (!identical(dim(counts), c(nrow(features), length(barcodes)))) {
    stop("Unexpected matrix dimensions for ", sample)
  }
  prefix_cell <- paste0(sample, "_")
  cells <- common_cells[startsWith(common_cells, prefix_cell)]
  raw_cells <- substring(cells, nchar(prefix_cell) + 1L)
  positions <- match(sub("-1$", "", raw_cells), sub("-1$", "", barcodes))
  if (anyNA(positions)) stop("Unmatched ATAC cells for ", sample)
  index_peaks <- peak_rows[[index]]
  mapping <- sparseMatrix(
    i = match(sample_bins[[index]], shared_bins),
    j = seq_along(index_peaks),
    x = 1,
    dims = c(length(shared_bins), length(index_peaks))
  )
  out <- mapping %*% counts[index_peaks, positions, drop = FALSE]
  rownames(out) <- shared_bins
  colnames(out) <- cells
  rm(counts, mapping)
  gc()
  as(out, "dgCMatrix")
}

message("Reading and binning control ATAC")
atac_control <- read_binned_atac(1L)
message("Reading and binning stimulated ATAC")
atac_stimulated <- read_binned_atac(2L)
atac_counts <- cbind(atac_control, atac_stimulated)
atac_counts <- atac_counts[, common_cells, drop = FALSE]
rm(atac_control, atac_stimulated)
gc()

detected <- Matrix::rowSums(atac_counts > 0)
keep_bins <- detected >= 50L & detected <= floor(0.995 * ncol(atac_counts))
atac_counts <- atac_counts[keep_bins, , drop = FALSE]
detected <- detected[keep_bins]
cell_totals <- Matrix::colSums(atac_counts)
if (any(cell_totals <= 0)) stop("Zero-coverage cells remain in the ATAC target")
tf <- atac_counts %*% Diagonal(x = 1 / cell_totals)
idf <- log1p(ncol(atac_counts) / detected)
tfidf <- Diagonal(x = idf) %*% tf
tfidf@x <- log1p(1e4 * tfidf@x)

set.seed(20260812L)
lsi_fit <- irlba(
  tfidf,
  nv = atac_rank + 1L,
  nu = 0L,
  maxit = 5000L,
  work = 50L
)
atac_lsi <- lsi_fit$v[, 2L:(atac_rank + 1L), drop = FALSE]
rownames(atac_lsi) <- common_cells
colnames(atac_lsi) <- paste0("ATAC_LSI_", seq_len(atac_rank))

label_subspace <- function(values) {
  values <- factor(values)
  matrix <- stats::model.matrix(~ values - 1)
  matrix <- sweep(matrix, 2L, colMeans(matrix), "-")
  rank <- nlevels(values) - 1L
  output <- qr.Q(qr(matrix))[, seq_len(rank), drop = FALSE]
  rownames(output) <- names(values)
  output
}

cell_type <- factor(metadata$cell_type)
condition <- factor(metadata$condition)
names(cell_type) <- names(condition) <- common_cells
targets <- list(
  CellType = label_subspace(cell_type),
  Stimulation = label_subspace(condition),
  ATAC = atac_lsi
)
target_ranks <- vapply(targets, ncol, integer(1))
stopifnot(target_ranks[["Stimulation"]] == 1L, target_ranks[["ATAC"]] == atac_rank)

saveRDS(list(cells=common_cells,targets=targets),target_file)
