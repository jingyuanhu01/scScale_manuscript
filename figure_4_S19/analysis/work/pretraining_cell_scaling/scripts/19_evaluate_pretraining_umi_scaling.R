#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(Matrix))

lab_root <- "@ROOT@"
root <- file.path(lab_root, "work/pretraining_cell_scaling")
package_dir <- file.path(lab_root, "packages/scScale/R")
for (path in sort(list.files(package_dir, pattern = "[.]R$", full.names = TRUE))) source(path)

# Keep the rank behavior identical to the corrected held-out pretraining analysis.
right_singular_vectors <- function(
  x, r = 10, drop_first = FALSE, use_irlba = TRUE, maxit = 4000, work = NULL
) {
  center_values <- attr(x, "row_center")
  x <- as_dense_matrix(x)
  if (!is.null(center_values)) x <- x - as.numeric(center_values)
  r_need <- as.integer(r) + as.integer(drop_first)
  r_eff <- min(r_need, nrow(x), ncol(x) - 1L)
  if (!is.finite(r_eff) || r_eff < 1L) return(NULL)
  iterative <- isTRUE(use_irlba) && requireNamespace("irlba", quietly = TRUE) &&
    r_eff < min(dim(x)) - 1L
  if (iterative) {
    if (is.null(work)) work <- min(min(dim(x)), max(5L * r_eff, 40L))
    fit <- irlba::irlba(x, nv = r_eff, nu = 0, maxit = maxit, work = work)
    zhat <- fit$v[, seq_len(r_eff), drop = FALSE]
  } else {
    fit <- svd(x, nu = 0, nv = r_eff)
    zhat <- fit$v[, seq_len(r_eff), drop = FALSE]
  }
  if (isTRUE(drop_first) && ncol(zhat) >= 2L) zhat <- zhat[, -1L, drop = FALSE]
  zhat <- zhat[, seq_len(min(as.integer(r), ncol(zhat))), drop = FALSE]
  rownames(zhat) <- colnames(x); colnames(zhat) <- paste0("z", seq_len(ncol(zhat)))
  zhat
}

output_dir <- file.path(root, "outputs/pretraining_umi_scaling/scscale_heldout")
checkpoint_dir <- file.path(output_dir, "checkpoints")
dir.create(checkpoint_dir, recursive = TRUE, showWarnings = FALSE)
methods <- c("pca", "scgpt", "geneformer", "scvi")
method_ranks <- c(pca = 10L, scgpt = 12L, geneformer = 12L, scvi = 12L)
method_dimensions <- c(pca = 10L, scgpt = 128L, geneformer = 256L, scvi = 128L)
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
analysis_seed <- 20260827L
evaluation_replicates <- 10L

dogma_pipeline <- file.path(lab_root, "work/dogma_seq/pca_scaling_pipeline")
data_dir <- file.path(lab_root, "work/dogma_seq/data/processed")
reference_cells <- readLines(file.path(dogma_pipeline, "outputs/03_umi_scaling/03_common_cells.txt"))
evaluation_cells <- readLines(file.path(dogma_pipeline, "outputs/06_heldout_cell_scaling/06_evaluation_cells.txt"))
training_cells <- readLines(file.path(dogma_pipeline, "outputs/06_heldout_cell_scaling/06_training_pool_cells.txt"))
if (length(reference_cells) != 21524L || length(evaluation_cells) != 5000L ||
    length(training_cells) != 16524L || length(intersect(evaluation_cells, training_cells)) ||
    !setequal(c(evaluation_cells, training_cells), reference_cells)) stop("Invalid fixed DOGMA split")

read_lines_gz <- function(path) {
  connection <- gzfile(path, open = "rt"); on.exit(close(connection)); readLines(connection)
}
read_binary_matrix <- function(path, nrow, ncol) {
  connection <- file(path, "rb"); on.exit(close(connection))
  matrix(readBin(connection, numeric(), n = nrow * ncol, size = 4L,
    endian = "little"), nrow = nrow, ncol = ncol, byrow = TRUE)
}
read_matched_adt <- function(sample_name, file_prefix, selected_cells) {
  barcodes <- read_lines_gz(file.path(data_dir, paste0(file_prefix, ".barcodes.txt.gz")))
  proteins <- read_lines_gz(file.path(data_dir, paste0(file_prefix, ".proteins.txt.gz")))
  connection <- gzfile(file.path(data_dir, paste0(file_prefix, ".mtx.gz")), open = "rt")
  on.exit(close(connection))
  counts <- as(readMM(connection), "CsparseMatrix")
  if (nrow(counts) == length(barcodes)) counts <- t(counts)
  prefix <- paste0(sample_name, "_")
  cells <- selected_cells[startsWith(selected_cells, prefix)]
  stripped <- sub("-1$", "", substring(cells, nchar(prefix) + 1L))
  index <- match(stripped, sub("-1$", "", barcodes))
  if (anyNA(index)) stop("Unmatched ADT cells")
  output <- counts[, index, drop = FALSE]
  rownames(output) <- make.unique(proteins); colnames(output) <- cells
  output
}

task_bank <- readRDS(file.path(dogma_pipeline, "outputs/04_task_targets/04_task_targets.rds"))
if (!identical(task_bank$cells, reference_cells)) stop("Task-bank cells disagree")
adt_counts <- cbind(
  read_matched_adt("DIG_CTRL", "GSM5065532_DIG_ctrl_ADT_allCounts", reference_cells),
  read_matched_adt("DIG_STIM", "GSM5065535_DIG_stim_ADT_allCounts", reference_cells)
)[, reference_cells, drop = FALSE]
depth <- Matrix::colSums(adt_counts); depth[!is.finite(depth) | depth <= 0] <- 1
adt_normalized <- t(log1p(sweep(as.matrix(adt_counts), 2L, depth, "/") * 1e4))
targets <- c(list(ADT = adt_normalized), task_bank$targets)[target_order]
rm(adt_counts, adt_normalized)

dummy_counts <- matrix(1, nrow = 1L, ncol = length(reference_cells),
  dimnames = list("dummy_feature", reference_cells))
views <- scscale_thin_umi(dummy_counts, sampling_rates = 1, n_replicates = 1,
  seed = analysis_seed)
reference_view_id <- views$reference$view_id

representation_directories <- function(method) {
  new_base <- if (method == "pca") {
    file.path(root, "outputs/pretraining_umi_scaling/dogma_pca_projections")
  } else {
    file.path(root, sprintf("outputs/pretraining_umi_scaling/dogma_%s_representations", method))
  }
  old_base <- if (method == "pca") {
    file.path(root, "outputs/cell_extension_12800k/dogma_pca_projections")
  } else {
    file.path(root, sprintf("outputs/cell_extension_12800k/dogma_%s_representations", method))
  }
  marker <- if (method == "pca") "scores.f32" else "embeddings.f32"
  new_dirs <- sort(list.dirs(new_base, recursive = FALSE, full.names = TRUE))
  new_dirs <- new_dirs[file.exists(file.path(new_dirs, marker))]
  old_dirs <- file.path(old_base, sprintf("sctab_seed%d_n222000_%s",
    0:2, if (method == "pca") "pca10" else method))
  directories <- c(new_dirs, old_dirs)
  if (length(new_dirs) != 18L || any(!file.exists(file.path(directories, marker)))) {
    stop("Incomplete representation bank for ", method)
  }
  directories
}
read_representation <- function(method, directory) {
  prefix <- if (method == "pca") "scores" else "embeddings"
  dims <- scan(file.path(directory, paste0(prefix, ".dims")), integer(), quiet = TRUE)
  values <- read_binary_matrix(file.path(directory, paste0(prefix, ".f32")), dims[[1L]], dims[[2L]])
  if (!identical(dim(values), c(length(reference_cells), method_dimensions[[method]])) ||
      any(!is.finite(values))) stop("Invalid representation: ", basename(directory))
  rownames(values) <- reference_cells
  values
}
parse_model <- function(method, id) {
  suffix <- if (method == "pca") "pca10" else method
  match_new <- regmatches(id, regexec(
    paste0("^sctab_seed([0-2])_n222000_rho([0-9]+)_", suffix, "$"), id))[[1L]]
  if (length(match_new) == 3L) {
    return(list(seed = as.integer(match_new[[2L]]), rate = as.integer(match_new[[3L]]) / 10000))
  }
  match_full <- regmatches(id, regexec(
    paste0("^sctab_seed([0-2])_n222000_", suffix, "$"), id))[[1L]]
  if (length(match_full) == 2L) return(list(seed = as.integer(match_full[[2L]]), rate = 1))
  stop("Cannot parse representation ID: ", id)
}

qc <- do.call(rbind, lapply(0:2, function(seed) read.csv(file.path(root,
  sprintf("data/pretraining_umi_scaling/seed_%d/umi_thinning_summary.csv", seed)))))
qc_key <- paste(qc$sampling_seed, qc$retention_rate)
if (nrow(qc) != 21L || anyDuplicated(qc_key)) stop("Invalid UMI QC bank")

all_rows <- list(); row_i <- 0L
for (method in methods) {
  for (directory in representation_directories(method)) {
    model_id <- basename(directory)
    parsed <- parse_model(method, model_id)
    representation <- read_representation(method, directory)
    grid_object <- scscale_representation_grid(
      views, setNames(list(t(representation)), reference_view_id),
      orientation = "dimension_by_cell")
    for (target_name in target_order) {
      checkpoint <- file.path(checkpoint_dir, paste0(model_id, "__", target_name, ".rds"))
      if (file.exists(checkpoint)) {
        result <- readRDS(checkpoint)
      } else {
        target <- targets[[target_name]]
        set.seed(analysis_seed)
        result <- scscale_representation_heldout_mi_grid(
          grid_object, t(target), n_grid = 16524L,
          evaluation_cells = evaluation_cells, cell_replicates = evaluation_replicates,
          r = 12L, x_rank = method_ranks[[method]], y_rank = min(12L, ncol(target)),
          target_input = "representation", center = TRUE, scale = FALSE,
          use_irlba = TRUE, seed = analysis_seed)
        temporary <- paste0(checkpoint, ".tmp")
        saveRDS(result, temporary); if (!file.rename(temporary, checkpoint)) stop("Cannot publish checkpoint")
      }
      result <- result[result$n == 16524L, , drop = FALSE]
      result$method <- method
      result$model_id <- model_id
      result$pretraining_seed <- parsed$seed
      result$retention_rate <- parsed$rate
      result$target <- target_name
      q <- qc[qc$sampling_seed == parsed$seed & abs(qc$retention_rate - parsed$rate) < 1e-12, ]
      if (nrow(q) != 1L) stop("Cannot align UMI QC: ", model_id)
      result$median_umi_per_cell <- q$retained_total_umi_median
      result$mean_umi_per_cell <- q$retained_total_umi_mean
      result$median_panel_umi_per_cell <- q$retained_panel_umi_median
      result$effective_pretraining_cells <- 222000L - q$zero_panel_cells
      row_i <- row_i + 1L; all_rows[[row_i]] <- as.data.frame(result)
      message("Completed UMI held-out evaluation: ", model_id, " / ", target_name)
    }
  }
}
grid <- do.call(rbind, all_rows)
if (nrow(grid) != 4L * 21L * 4L * evaluation_replicates || any(!is.finite(grid$I_empirical))) {
  stop("Invalid pretraining UMI evaluation grid")
}
write.csv(grid, file.path(output_dir, "pretraining_umi_mi_replicates.csv"), row.names = FALSE)
points <- aggregate(I_empirical ~ method + model_id + pretraining_seed + retention_rate +
  median_umi_per_cell + mean_umi_per_cell + median_panel_umi_per_cell +
  effective_pretraining_cells + target, data = grid, FUN = mean)
names(points)[names(points) == "I_empirical"] <- "I_heldout"
write.csv(points, file.path(output_dir, "pretraining_umi_mi_points.csv"), row.names = FALSE)

metadata <- list(
  pretraining_cells = 222000L,
  retention_rates = sort(unique(points$retention_rate)),
  pretraining_replicates = 3L,
  evaluation_cells = 5000L,
  cca_training_cells = 16524L,
  evaluation_replicates = evaluation_replicates,
  x_axis = "observed median whole-transcriptome retained UMI per cell",
  methods = methods,
  targets = target_order,
  analysis_seed = analysis_seed
)
dput(metadata, file = file.path(output_dir, "metadata.R"))
writeLines("pretraining UMI held-out evaluation complete", file.path(output_dir, "_SUCCESS"))
print(metadata)
