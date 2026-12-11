#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(doParallel)
  library(ggplot2)
  library(jsonlite)
  library(WGCNA)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_dir <- file.path(work, "outputs/29_wgcna_input")
graph_points_file <- file.path(work, "outputs/27_graph_spectral_mi/27_graph_spectral_mi_points.csv")
output_dir <- file.path(work, "outputs/30_wgcna_network_preservation")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

manifest <- fromJSON(file.path(input_dir, "29_manifest.json"), simplifyDataFrame = TRUE)
binary_dir <- Sys.getenv("WGCNA_BINARY_DIR", manifest$binary_directory)
stopifnot(dir.exists(binary_dir), manifest$n_cells == 5868L, manifest$n_genes == 2000L)
genes <- read.csv(file.path(input_dir, "29_genes.csv.gz"), stringsAsFactors = FALSE)$gene

read_float32_matrix <- function(path, nrow, ncol) {
  connection <- file(path, open = "rb")
  on.exit(close(connection))
  values <- readBin(connection, what = "numeric", n = nrow * ncol,
                    size = 4L, signed = TRUE, endian = "little")
  if (length(values) != nrow * ncol || any(!is.finite(values))) {
    stop("Invalid float32 expression matrix: ", path)
  }
  matrix(values, nrow = nrow, ncol = ncol, byrow = TRUE,
         dimnames = list(NULL, genes))
}

allowWGCNAThreads(nThreads = as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "8")))
n_parallel <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "8"))
registerDoParallel(cores = n_parallel)
file_table <- manifest$files
expressions <- lapply(file_table$file, function(name) {
  read_float32_matrix(file.path(binary_dir, name), manifest$n_cells, manifest$n_genes)
})
names(expressions) <- file_table$view_name
reference <- expressions[["reference"]]
reference_sd <- apply(reference, 2, sd)
keep_genes <- is.finite(reference_sd) & reference_sd > 1e-8
if (sum(!keep_genes) > 0L) {
  cat("Removing ", sum(!keep_genes), " reference-constant genes before WGCNA\n", sep = "")
}
genes <- genes[keep_genes]
expressions <- lapply(expressions, function(x) x[, keep_genes, drop = FALSE])
reference <- expressions[["reference"]]

powers <- c(1:12, 14, 16, 18, 20)
soft <- pickSoftThreshold(
  reference, powerVector = powers, networkType = "signed",
  corFnc = "cor", corOptions = list(use = "p"),
  blockSize = 2000, verbose = 2
)
fit_indices <- soft$fitIndices
names(fit_indices)[names(fit_indices) == "Power"] <- "power"
negative_slope <- is.finite(fit_indices$slope) & fit_indices$slope < 0
passing <- negative_slope & is.finite(fit_indices$SFT.R.sq) & fit_indices$SFT.R.sq >= 0.80
if (any(passing)) {
  selected_power <- min(fit_indices$power[passing])
  power_rule <- "lowest negative-slope power with signed scale-free R^2 >= 0.80"
} else {
  candidates <- which(negative_slope & is.finite(fit_indices$SFT.R.sq))
  if (!length(candidates)) candidates <- which(is.finite(fit_indices$SFT.R.sq))
  selected_power <- fit_indices$power[candidates[which.max(fit_indices$SFT.R.sq[candidates])]]
  power_rule <- "maximum signed scale-free R^2 because no negative-slope power reached 0.80"
}
fit_indices$selected <- fit_indices$power == selected_power
fit_indices$selection_rule <- power_rule
write.csv(fit_indices, file.path(output_dir, "30_soft_threshold_audit.csv"), row.names = FALSE)

signed_adjacency <- function(x, power) {
  # Step 29 already standardizes every gene within donor. Summing the three
  # within-donor cross-products and dividing by n-3 gives the donor-adjusted
  # Pearson matrix used by step 27. Constant shallow-depth genes naturally
  # have zero off-diagonal correlation rather than undefined correlations.
  correlation <- crossprod(x) / (nrow(x) - 3L)
  correlation <- pmin(pmax(correlation, -1), 1)
  adjacency <- ((1 + correlation) / 2)^power
  diag(adjacency) <- 1
  adjacency
}
adjacencies <- lapply(expressions, signed_adjacency, power = selected_power)
rm(expressions)
invisible(gc())

# Use the same prespecified rank as graph MI to define eight reference-only
# spectral modules. WGCNA preservation accepts externally defined modules;
# this avoids forcing an activation-dominated network into one dynamic-tree
# module while keeping the preservation statistic fully standard.
spectral_rank <- 8L
spectral <- eigen(adjacencies[[1]], symmetric = TRUE)
embedding <- spectral$vectors[, seq_len(spectral_rank), drop = FALSE]
row_norm <- sqrt(rowSums(embedding^2))
row_norm[row_norm <= 0 | !is.finite(row_norm)] <- 1
embedding <- embedding / row_norm
set.seed(20260819)
clusters <- kmeans(embedding, centers = spectral_rank, nstart = 100, iter.max = 1000)$cluster
module_colors <- labels2colors(clusters)
if (length(module_colors) != length(genes)) stop("Module label length mismatch")
module_table <- data.frame(gene = genes, module = module_colors, stringsAsFactors = FALSE)
module_sizes <- as.data.frame(table(module_table$module), stringsAsFactors = FALSE)
names(module_sizes) <- c("module", "module_size")
if (nrow(module_sizes) != spectral_rank || min(module_sizes$module_size) < 20L) {
  stop("Reference spectral modules are missing or too small")
}
module_table <- merge(module_table, module_sizes, by = "module", all.x = TRUE, sort = FALSE)
write.csv(module_table, file.path(output_dir, "30_reference_modules.csv"), row.names = FALSE)
write.csv(module_sizes, file.path(output_dir, "30_reference_module_sizes.csv"), row.names = FALSE)
write.csv(data.frame(component = seq_len(spectral_rank),
                     reference_adjacency_eigenvalue = spectral$values[seq_len(spectral_rank)]),
          file.path(output_dir, "30_reference_adjacency_eigenvalues.csv"), row.names = FALSE)

multi_data <- lapply(adjacencies, function(x) list(data = x))
multi_color <- list(reference = module_colors)
# WGCNA 1.74's adjacency branch reaches one observed-statistics path where
# weightsRef is read before assignment, although weights are unused when
# dataIsExpr=FALSE. Initialize it session-locally; do not alter package files.
invisible(suppressMessages(capture.output(trace(
  ".modulePreservationInternal", tracer = quote(weightsRef <- NULL),
  where = asNamespace("WGCNA"), print = FALSE
))))
preservation <- modulePreservation(
  multiData = multi_data, multiColor = multi_color,
  dataIsExpr = FALSE, networkType = "signed",
  referenceNetworks = 1, testNetworks = seq.int(2, length(multi_data)),
  nPermutations = 200, includekMEallInSummary = FALSE,
  restrictSummaryForGeneralNetworks = TRUE,
  calculateQvalue = FALSE, randomSeed = 20260819,
  maxGoldModuleSize = 1000, maxModuleSize = 2000,
  quickCor = 0, calculateCor.kIMall = FALSE,
  calculateClusterCoeff = FALSE, useInterpolation = FALSE,
  checkData = TRUE, savePermutedStatistics = FALSE,
  parallelCalculation = TRUE, verbose = 2
)
invisible(suppressMessages(capture.output(
  untrace(".modulePreservationInternal", where = asNamespace("WGCNA"))
)))
registerDoSEQ()
saveRDS(preservation, file.path(output_dir, "30_wgcna_module_preservation.rds"))

reference_adjacency <- adjacencies[[1]]
diag(reference_adjacency) <- 0
upper <- upper.tri(reference_adjacency, diag = FALSE)
reference_edges <- reference_adjacency[upper]
n_top_edges <- 10000L
reference_top <- order(reference_edges, decreasing = TRUE)[seq_len(n_top_edges)]
non_grey_modules <- setdiff(sort(unique(module_colors)), "grey")
if (length(non_grey_modules) < 2L) stop("Fewer than two non-grey reference modules")

module_rows <- list()
global_rows <- list()
for (j in seq.int(2, length(adjacencies))) {
  view <- file_table[j, ]
  test_adjacency <- adjacencies[[j]]
  diag(test_adjacency) <- 0
  z_table <- preservation$preservation$Z[[1]][[j]]
  z_table$module <- rownames(z_table)
  test_edges <- test_adjacency[upper]
  test_top <- order(test_edges, decreasing = TRUE)[seq_len(n_top_edges)]
  top_overlap <- length(intersect(reference_top, test_top)) / n_top_edges
  for (module in non_grey_modules) {
    use <- module_colors == module
    k_reference <- rowSums(reference_adjacency[use, use, drop = FALSE])
    k_test <- rowSums(test_adjacency[use, use, drop = FALSE])
    k_correlation <- if (sum(use) >= 3L && sd(k_reference) > 0 && sd(k_test) > 0) {
      cor(k_reference, k_test, method = "pearson")
    } else NA_real_
    z_row <- z_table[z_table$module == module, , drop = FALSE]
    if (nrow(z_row) != 1L) stop("Missing WGCNA preservation row for module ", module)
    module_rows[[length(module_rows) + 1L]] <- data.frame(
      sampling_rate_of_query_pool = view$sampling_rate_of_query_pool,
      median_hvg_umi = view$median_hvg_umi,
      module = module, module_size = sum(use),
      Zsummary = z_row$Zsummary.pres,
      Zdensity = z_row$Zdensity.pres,
      Zconnectivity = z_row$Zconnectivity.pres,
      intramodular_connectivity_correlation = k_correlation
    )
  }
  global_rows[[length(global_rows) + 1L]] <- data.frame(
    sampling_rate_of_query_pool = view$sampling_rate_of_query_pool,
    median_hvg_umi = view$median_hvg_umi,
    top_edge_overlap_fraction = top_overlap,
    all_edge_spearman = cor(reference_edges, test_edges, method = "spearman")
  )
  cat(sprintf("preservation rate=%g U=%g top-edge overlap=%.4f\n",
              view$sampling_rate_of_query_pool, view$median_hvg_umi, top_overlap))
}

module_metrics <- do.call(rbind, module_rows)
global_metrics <- do.call(rbind, global_rows)
if (any(!is.finite(module_metrics$Zsummary)) ||
    any(!is.finite(module_metrics$intramodular_connectivity_correlation))) {
  stop("Non-finite module preservation metrics")
}
write.csv(module_metrics, file.path(output_dir, "30_module_preservation_by_depth.csv"), row.names = FALSE)
write.csv(global_metrics, file.path(output_dir, "30_global_network_concordance_by_depth.csv"), row.names = FALSE)

quantile_summary <- function(values) c(
  median = median(values), lower = unname(quantile(values, 0.25)),
  upper = unname(quantile(values, 0.75))
)
aggregate_metric <- function(column, metric, label) {
  groups <- split(module_metrics[[column]], module_metrics$median_hvg_umi)
  rows <- lapply(names(groups), function(depth) {
    summary <- quantile_summary(groups[[depth]])
    rate <- unique(module_metrics$sampling_rate_of_query_pool[module_metrics$median_hvg_umi == as.numeric(depth)])
    data.frame(sampling_rate_of_query_pool = rate, median_hvg_umi = as.numeric(depth),
               metric = metric, metric_label = label,
               value = summary[["median"]], lower = summary[["lower"]], upper = summary[["upper"]])
  })
  do.call(rbind, rows)
}
aggregate <- rbind(
  aggregate_metric("Zsummary", "median_Zsummary", "WGCNA module preservation Zsummary"),
  aggregate_metric("intramodular_connectivity_correlation", "median_kWithin_correlation",
                   "Intramodular connectivity correlation"),
  data.frame(
    sampling_rate_of_query_pool = global_metrics$sampling_rate_of_query_pool,
    median_hvg_umi = global_metrics$median_hvg_umi,
    metric = "top_edge_overlap", metric_label = "Top-10,000 edge recovery",
    value = global_metrics$top_edge_overlap_fraction,
    lower = global_metrics$top_edge_overlap_fraction,
    upper = global_metrics$top_edge_overlap_fraction
  )
)
aggregate <- aggregate[order(aggregate$metric, aggregate$median_hvg_umi), ]
write.csv(aggregate, file.path(output_dir, "30_network_preservation_summary.csv"), row.names = FALSE)

graph_mi <- read.csv(graph_points_file)
graph_mi <- graph_mi[graph_mi$replicate == 1L,
                     c("sampling_rate_of_query_pool", "I_empirical")]
wide <- reshape(aggregate[, c("sampling_rate_of_query_pool", "metric", "value")],
                idvar = "sampling_rate_of_query_pool", timevar = "metric", direction = "wide")
merged <- merge(wide, graph_mi, by = "sampling_rate_of_query_pool", all = FALSE)
correlation_rows <- lapply(setdiff(names(wide), "sampling_rate_of_query_pool"), function(column) {
  data.frame(
    metric = sub("^value\\.", "", column),
    pearson_with_graph_mi = cor(merged[[column]], merged$I_empirical, method = "pearson"),
    spearman_with_graph_mi = cor(merged[[column]], merged$I_empirical, method = "spearman")
  )
})
write.csv(do.call(rbind, correlation_rows),
          file.path(output_dir, "30_metric_correlations_with_graph_mi.csv"), row.names = FALSE)

thresholds <- data.frame(
  metric_label = c("WGCNA module preservation Zsummary", "WGCNA module preservation Zsummary",
                   "Intramodular connectivity correlation", "Top-10,000 edge recovery"),
  threshold = c(2, 10, 0, n_top_edges / choose(length(genes), 2))
)
plot <- ggplot(aggregate, aes(median_hvg_umi, value)) +
  geom_hline(data = thresholds, aes(yintercept = threshold),
             color = "#94A3B8", linewidth = 0.55, linetype = "dotted",
             inherit.aes = FALSE) +
  geom_ribbon(aes(ymin = lower, ymax = upper), fill = "#DBEAFE", alpha = 0.8) +
  geom_line(color = "#2563EB", linewidth = 1.1) +
  geom_point(color = "#0F172A", size = 2.2) +
  facet_wrap(~metric_label, scales = "free_y", nrow = 1) +
  scale_x_continuous(limits = c(0, 455), expand = expansion(mult = c(0, 0.01))) +
  labs(
    title = "Coexpression-network preservation across RNA depth",
    subtitle = paste0(
      "Reference spectral modules frozen across query depths · median and IQR across ",
      length(non_grey_modules), " modules · replicate 1"
    ),
    x = "Median query UMI per cell within 2,000 HVGs", y = NULL,
    caption = paste0(
      "WGCNA: 200 permutations, signed network, power ", selected_power,
      " · dotted rules: Zsummary 2/10, zero hub concordance, and random top-edge overlap."
    )
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(color = "#64748B", size = 9.5),
    strip.text = element_text(face = "bold", size = 9.5),
    panel.grid.major.y = element_line(color = "#E5E7EB", linewidth = 0.4),
    plot.caption = element_text(hjust = 0, size = 8.2, color = "#64748B", margin = margin(t = 8)),
    panel.spacing = grid::unit(1.1, "lines"), plot.margin = margin(10, 12, 12, 14)
  )
ggsave(file.path(output_dir, "30_network_preservation_over_umi.png"), plot,
       width = 12.8, height = 5.0, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "30_network_preservation_over_umi.pdf"), plot,
       width = 12.8, height = 5.0, bg = "white")

config <- list(
  reference_modules = "rank-8 spectral k-means on the reference WGCNA signed adjacency",
  spectral_rank = spectral_rank,
  soft_threshold_power = selected_power, soft_threshold_selection_rule = power_rule,
  network_type = "signed", TOM_type = "signed", cor = "Pearson",
  n_permutations = 200, query_replicate = 1,
  module_preservation_input = "signed adjacency matrices (dataIsExpr = FALSE)",
  WGCNA_1_74_compatibility = paste(
    "session-local initialization weightsRef=NULL in adjacency-mode internal function;",
    "package files unchanged"
  ),
  n_network_genes = length(genes),
  aggregate = "median and IQR across non-grey reference modules",
  top_edges = n_top_edges, seed = 20260819
)
write_json(config, file.path(output_dir, "30_config.json"), pretty = TRUE, auto_unbox = TRUE)
cat("Saved WGCNA network-preservation metrics to ", output_dir, "\n", sep = "")
