#!/usr/bin/env Rscript

# Package-native held-out evaluation of every frozen pretraining representation.
suppressPackageStartupMessages(library(Matrix))

lab_root <- "@ROOT@"
root <- "@ROOT@/work/pretraining_cell_scaling"
package_dir <- file.path(lab_root, "packages/scScale/R")
for (path in sort(list.files(package_dir, pattern = "[.]R$", full.names = TRUE))) source(path)

# Analysis-local correction for an uncovered edge case in the working-tree
# helper: centering across cells reduces the cell-axis rank, not the number of
# representation rows. The package's nrow(x)-1 cap otherwise drops PCA from
# rank 10 to 9 and makes a one-row stimulation target rank zero.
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

output_dir <- file.path(root, "outputs/cell_extension_12800k/scscale_heldout_pretraining")
checkpoint_dir <- file.path(output_dir, "checkpoints_rankfix_v2")
dir.create(checkpoint_dir, recursive = TRUE, showWarnings = FALSE)
methods <- c("pca", "scgpt", "geneformer", "scvi")
method_ranks <- c(pca = 10L, scgpt = 12L, geneformer = 12L, scvi = 12L)
method_dimensions <- c(pca = 10L, scgpt = 128L, geneformer = 256L, scvi = 128L)
target_order <- c("ADT", "ATAC", "CellType", "Stimulation")
n_grid <- c(500L, 1000L, 2220L, 4440L, 8880L, 12000L, 16000L)
cell_replicates <- 10L
analysis_seed <- 20260825L

dogma_pipeline <- file.path(lab_root, "work/dogma_seq/pca_scaling_pipeline")
data_dir <- file.path(lab_root, "work/dogma_seq/data/processed")
reference_cells <- readLines(file.path(dogma_pipeline,
  "outputs/03_umi_scaling/03_common_cells.txt"))
evaluation_cells <- readLines(file.path(dogma_pipeline,
  "outputs/06_heldout_cell_scaling/06_evaluation_cells.txt"))
training_cells <- readLines(file.path(dogma_pipeline,
  "outputs/06_heldout_cell_scaling/06_training_pool_cells.txt"))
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
targets <- c(list(ADT = adt_normalized), task_bank$targets)
targets <- targets[target_order]
if (!setequal(names(targets), target_order)) stop("Target bank is incomplete")
rm(adt_counts, adt_normalized)

# A one-view scScale container is sufficient because UMI depth is fixed here.
dummy_counts <- matrix(1, nrow = 1L, ncol = length(reference_cells),
  dimnames = list("dummy_feature", reference_cells))
views <- scscale_thin_umi(dummy_counts, sampling_rates = 1, n_replicates = 1,
  seed = analysis_seed)
reference_view_id <- views$reference$view_id

representation_directories <- function(method) {
  base <- if (method == "pca") {
    file.path(root, "outputs/cell_extension_6400k/dogma_pca_projections")
  } else {
    file.path(root, sprintf("outputs/cell_extension_6400k/dogma_%s_representations", method))
  }
  directories <- sort(c(list.dirs(base, recursive = FALSE, full.names = TRUE),
    list.dirs(sub('cell_extension_6400k', 'cell_extension_12800k', base),
      recursive = FALSE, full.names = TRUE)))
  marker <- if (method == "pca") "scores.f32" else "embeddings.f32"
  directories[file.exists(file.path(directories, marker))]
}
read_representation <- function(method, directory) {
  prefix <- if (method == "pca") "scores" else "embeddings"
  dims <- scan(file.path(directory, paste0(prefix, ".dims")), integer(), quiet = TRUE)
  values <- read_binary_matrix(file.path(directory, paste0(prefix, ".f32")), dims[[1L]], dims[[2L]])
  if (!identical(dim(values), c(length(reference_cells), method_dimensions[[method]])) ||
      any(!is.finite(values))) stop("Invalid representation: ", basename(directory))
  cell_file <- if (method == 'pca') file.path(dirname(directory), 'cells.txt') else file.path(directory, 'cells.txt')
  if (!identical(readLines(cell_file), reference_cells)) stop('Representation cell order mismatch: ', directory)
  rownames(values) <- reference_cells
  values
}
parse_model <- function(method, id) {
  suffix <- if (method == "pca") "pca10" else method
  match <- regmatches(id, regexec(paste0("^sctab_seed([0-2])_n([0-9]+)_", suffix, "$"), id))[[1L]]
  if (length(match) != 3L) stop("Cannot parse representation ID: ", id)
  list(seed = as.integer(match[[2L]]), cells = as.integer(match[[3L]]))
}

previous_checkpoints <- file.path(root, 'outputs/cell_extension_6400k/scscale_heldout_pretraining/checkpoints_rankfix_v2')
replay_checks <- list()
all_rows <- list(); row_i <- 0L
for (method in methods) {
  directories <- representation_directories(method)
  if (length(directories) != 42L) stop("Expected 42 ", method, " representations")
  for (directory in directories) {
    model_id <- basename(directory)
    parsed <- parse_model(method, model_id)
    if (!parsed$cells %in% c(2220L,4440L,8880L,17760L,35520L,71040L,142080L,222000L,444000L,888000L,1600000L,3200000L,6400000L,12800000L)) stop("Unexpected size")
    representation <- read_representation(method, directory)
    grid_object <- scscale_representation_grid(
      views, setNames(list(t(representation)), reference_view_id),
      orientation = "dimension_by_cell")
    for (target_name in target_order) {
      checkpoint <- file.path(checkpoint_dir, paste0(model_id, "__", target_name, ".rds"))
      previous <- file.path(previous_checkpoints, basename(checkpoint))
      replay <- parsed$cells == 6400000L && parsed$seed == 0L
      if (file.exists(checkpoint)) {
        result <- readRDS(checkpoint)
      } else if (file.exists(previous) && !replay) {
        result <- readRDS(previous)
      } else {
        target <- targets[[target_name]]
        if (is.null(rownames(target)) || !identical(rownames(target), reference_cells)) {
          stop("Target cell order mismatch: ", target_name)
        }
        set.seed(analysis_seed)
        result <- scscale_representation_heldout_mi_grid(
          grid_object, t(target), n_grid = n_grid,
          evaluation_cells = evaluation_cells, cell_replicates = cell_replicates,
          r = 12L, x_rank = method_ranks[[method]], y_rank = min(12L, ncol(target)),
          target_input = "representation", center = TRUE, scale = FALSE,
          use_irlba = TRUE, seed = analysis_seed)
        temporary <- paste0(checkpoint, ".tmp")
        saveRDS(result, temporary); if (!file.rename(temporary, checkpoint)) stop("Cannot publish checkpoint")
      }
      if (replay) {
        reference <- readRDS(previous)
        difference <- max(abs(result$I_empirical - reference$I_empirical))
        if (nrow(result) != nrow(reference) || !is.finite(difference) || difference > 1e-6)
          stop('Historical evaluation replay mismatch: ', model_id, ' / ', target_name, ' / ', difference)
        replay_checks[[paste(model_id, target_name, sep='__')]] <- difference
        result <- reference
      }
      result$method <- method
      result$model_id <- model_id
      result$pretraining_seed <- parsed$seed
      result$pretraining_cells <- parsed$cells
      result$target <- target_name
      row_i <- row_i + 1L; all_rows[[row_i]] <- as.data.frame(result)
      message("Completed scScale held-out grid: ", model_id, " / ", target_name)
    }
  }
}
grid <- do.call(rbind, all_rows)
if (nrow(grid) != 4L * 42L * 4L * 8L * cell_replicates || any(!is.finite(grid$I_empirical)) ||
    any(grid$evaluation_n != 5000L) || any(grid$training_pool_n != 16524L)) stop("Invalid held-out grid")
write.csv(grid, file.path(output_dir, "scscale_downstream_cell_grid.csv"), row.names = FALSE)

full <- grid[grid$n == 16524L, ]
outer <- aggregate(I_empirical ~ method + model_id + pretraining_seed + pretraining_cells + target,
  data = full, FUN = mean)
names(outer)[names(outer) == "I_empirical"] <- "I_heldout"
outer$x_rank <- method_ranks[outer$method]
outer$target_rank <- NA_integer_; outer$cca_rank <- outer$x_rank
outer$cca_training_cells <- 16524L; outer$evaluation_cells <- 5000L
write.csv(outer, file.path(output_dir, "scscale_outer_pretraining_points.csv"), row.names = FALSE)

legacy <- read.csv(file.path(root,
  "outputs/pretraining_cell_scaling_fits/pretraining_cell_mi_points_all_methods.csv"))
legacy$sampling_seed <- as.integer(legacy$sampling_seed)
comparison <- merge(
  outer[, c("method", "pretraining_seed", "pretraining_cells", "target", "I_heldout")],
  legacy[, c("method", "sampling_seed", "pretraining_cells", "target", "I_heldout")],
  by.x = c("method", "pretraining_seed", "pretraining_cells", "target"),
  by.y = c("method", "sampling_seed", "pretraining_cells", "target"), suffixes = c("_scscale", "_legacy"))
comparison$absolute_difference <- abs(comparison$I_heldout_scscale - comparison$I_heldout_legacy)
if (nrow(comparison) != 384L) stop("Could not align legacy and scScale points")
write.csv(comparison, file.path(output_dir, "scscale_vs_legacy_point_comparison.csv"), row.names = FALSE)

metadata <- list(
  package_source = package_dir,
  package_source_md5 = as.list(tools::md5sum(sort(list.files(package_dir, pattern = "[.]R$", full.names = TRUE)))),
  R_version = R.version.string,
  function_name = "scscale_representation_heldout_mi_grid",
  analysis_local_helper_fix = paste(
    "right_singular_vectors rank cap changed from min(r,nrow-1,ncol-1)",
    "to min(r,nrow,ncol-1); exact SVD used near full row rank"
  ),
  pretraining_cell_definition = "upstream scTab cells used to fit each frozen representation",
  downstream_n_definition = "DOGMA training cells used to fit CCA directions",
  evaluation_cells = 5000L, training_pool_cells = 16524L,
  n_grid = sort(unique(grid$n)), cell_replicates = cell_replicates,
  analysis_seed = analysis_seed,
  sampling = "nested training subsets per replicate; one fixed evaluation set",
  maximum_absolute_difference_from_legacy = max(comparison$absolute_difference),
  mean_absolute_difference_from_legacy = mean(comparison$absolute_difference)
)
dput(metadata, file = file.path(output_dir, "metadata.R"))
writeLines("scScale held-out representation grids complete", file.path(output_dir, "_SUCCESS"))
write.csv(data.frame(check=names(replay_checks), max_absolute_difference=unlist(replay_checks)),
  file.path(output_dir, 'historical_replay_checks.csv'), row.names=FALSE)
print(metadata)
