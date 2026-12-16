# Shared DOGMA cell-type target for Figure 2 and Figure S19.
# Recovered from the one-to-one mapping of each saved Seurat cluster to
# its annotation in the original 21,902-cell metadata. Cluster 6 is absent.
# These IDs are specific to the original clustering, not a new Seurat fit.
dogma_cluster_types <- c(
  "0" = "CD4 T", "1" = "CD4 T", "2" = "Activated T", "3" = "Activated T",
  "4" = "CD8 T", "5" = "CD8 T", "7" = "Activated T", "8" = "MAIT / NKT",
  "9" = "B", "10" = "Activated T", "11" = "NK", "12" = "Treg",
  "13" = "Monocyte", "14" = "Dendritic", "15" = "Activated T"
)

dogma_cell_types <- function(metadata_path, cells) {
  stopifnot(length(cells) == 21524L, !anyDuplicated(cells))
  meta <- read.csv(metadata_path, row.names = 1L, check.names = FALSE,
                   stringsAsFactors = FALSE)
  if (!all(cells %in% rownames(meta))) stop("Missing DOGMA cells")
  meta <- meta[cells, , drop = FALSE]
  columns <- intersect(c("seurat_clusters", "RNA_snn_res.0.5"), names(meta))
  if (length(columns)) {
    ids <- as.character(meta[[columns[1L]]])
    if (!all(vapply(columns, function(k) identical(ids, as.character(meta[[k]])),
                    logical(1)))) stop("Conflicting cluster assignments")
    # Check the ordered cluster IDs before applying a cluster-number lookup.
    tmp <- tempfile()
    on.exit(unlink(tmp))
    writeBin(charToRaw(paste0(paste(ids, collapse = "\n"), "\n")), tmp)
    if (tools::md5sum(tmp)[[1L]] != "cc34803e582832241772bf369a393991")
      stop("Expected the original DOGMA clustering and common-cell order")
    labels <- unname(dogma_cluster_types[ids])
    if ("cell_type" %in% names(meta) && !identical(labels, as.character(meta$cell_type)))
      stop("Recorded cell types disagree with the original cluster mapping")
  } else {
    if (!"cell_type" %in% names(meta)) stop("Supply original cluster IDs or cell_type")
    labels <- as.character(meta$cell_type)
  }
  stopifnot(!anyNA(labels), setequal(labels, unname(dogma_cluster_types)))
  setNames(labels, cells)
}

# Original function from 04_prepare_task_targets.R.

label_subspace <- function(values) {
  values <- factor(values)
  matrix <- stats::model.matrix(~ values - 1)
  matrix <- sweep(matrix, 2L, colMeans(matrix), "-")
  rank <- nlevels(values) - 1L
  output <- qr.Q(qr(matrix))[, seq_len(rank), drop = FALSE]
  rownames(output) <- names(values)
  output
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 3L) stop("Expected metadata.csv.gz dogma_ordered_cells.txt output.rds")
  cells <- readLines(args[2L])
  labels <- dogma_cell_types(args[1L], cells)
  target <- label_subspace(labels)
  stopifnot(identical(dim(target), c(21524L, 8L)), identical(rownames(target), cells))
  saveRDS(list(cells = cells, targets = list(CellType = target)), args[3L])
}
