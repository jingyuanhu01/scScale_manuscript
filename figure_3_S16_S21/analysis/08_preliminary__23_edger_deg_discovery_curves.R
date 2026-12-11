#!/usr/bin/env Rscript

root <- Sys.getenv("SCALING_LAW_ROOT", "/n/holylabs/rongma_lab/Lab/scaling_law")
.libPaths(c(file.path(root, "r_libs"), file.path(root, ".rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(edgeR)
  library(ggplot2)
  library(jsonlite)
})

work <- file.path(root, "jingyuan/figure3_tcell_mi_validation")
input_dir <- file.path(work, "outputs/22_deg_discovery_curves")
marker_file <- file.path(work, "outputs/20_deg_marker_contrast_mi/20_reference_marker_panel.csv")
output_dir <- file.path(work, "outputs/23_edger_deg_discovery_curves")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

cell_types <- c("TN", "TCM", "TEM", "TEMRA", "nTreg", "Other")
colors <- c(
  TN = "#2453D4", TCM = "#2F9E61", TEM = "#E87521",
  TEMRA = "#C43C39", nTreg = "#7851A9", Other = "#6B7280"
)
fdr_threshold <- 0.05
metadata <- read.csv(
  file.path(input_dir, "22_pseudobulk_sample_metadata.csv.gz"),
  check.names = FALSE, stringsAsFactors = FALSE
)
count_frame <- read.csv(
  file.path(input_dir, "22_pseudobulk_marker_counts.csv.gz"),
  check.names = FALSE, stringsAsFactors = FALSE
)
marker_panel <- read.csv(marker_file, check.names = FALSE, stringsAsFactors = FALSE)
marker_genes <- marker_panel$gene
stopifnot(
  nrow(marker_panel) == 300L,
  length(unique(marker_genes)) == 300L,
  identical(metadata$sample_id, count_frame$sample_id),
  all(marker_genes %in% colnames(count_frame)),
  all(metadata$library_size_all_genes > 0),
  all(metadata$group %in% c("target", "rest"))
)

task_keys <- unique(metadata[c(
  "sampling_rate_of_heldout_pool", "replicate", "median_hvg_umi", "Cell_type"
)])
task_keys <- task_keys[order(
  task_keys$sampling_rate_of_heldout_pool,
  task_keys$replicate,
  match(task_keys$Cell_type, cell_types)
), ]

metric_rows <- vector("list", nrow(task_keys))
gene_rows <- vector("list", nrow(task_keys))
for (task_index in seq_len(nrow(task_keys))) {
  task <- task_keys[task_index, ]
  selected_rows <-
    metadata$sampling_rate_of_heldout_pool == task$sampling_rate_of_heldout_pool &
    metadata$replicate == task$replicate &
    metadata$Cell_type == task$Cell_type
  sample_data <- metadata[selected_rows, ]
  sample_counts <- count_frame[selected_rows, marker_genes, drop = FALSE]
  stopifnot(
    identical(sample_data$sample_id, count_frame$sample_id[selected_rows]),
    all(table(sample_data$stratum) == 2L),
    all(table(sample_data$group) == nrow(sample_data) / 2L)
  )
  sample_data$group <- factor(sample_data$group, levels = c("rest", "target"))
  sample_data$stratum <- factor(sample_data$stratum)
  design <- model.matrix(~ stratum + group, data = sample_data)
  if (qr(design)$rank != ncol(design)) {
    stop("Pseudobulk design is not full rank for task ", task_index)
  }

  y <- DGEList(
    counts = t(as.matrix(sample_counts)),
    lib.size = sample_data$library_size_all_genes
  )
  y$samples$norm.factors <- 1
  y <- estimateDisp(y, design, robust = TRUE)
  fit <- glmQLFit(y, design, robust = TRUE)
  test <- glmQLFTest(fit, coef = ncol(design))
  result <- test$table
  result$gene <- rownames(result)

  target_genes <- marker_panel$gene[marker_panel$Cell_type == task$Cell_type]
  target <- result[match(target_genes, result$gene), , drop = FALSE]
  stopifnot(nrow(target) == 50L, !anyNA(target$gene))
  p_two_sided <- pmin(pmax(target$PValue, 0), 1)
  p_one_sided <- ifelse(
    target$logFC >= 0,
    p_two_sided / 2,
    1 - p_two_sided / 2
  )
  q_value <- p.adjust(p_one_sided, method = "BH")
  detected <- q_value < fdr_threshold & target$logFC > 0

  metric_rows[[task_index]] <- data.frame(
    sampling_rate_of_heldout_pool = task$sampling_rate_of_heldout_pool,
    replicate = task$replicate,
    median_hvg_umi = task$median_hvg_umi,
    Cell_type = task$Cell_type,
    n_reference_markers = 50L,
    n_pseudobulk_pairs = nlevels(sample_data$stratum),
    residual_df = min(fit$df.residual),
    common_dispersion = y$common.dispersion,
    n_detected = sum(detected),
    fraction_detected = mean(detected)
  )
  gene_rows[[task_index]] <- data.frame(
    sampling_rate_of_heldout_pool = task$sampling_rate_of_heldout_pool,
    replicate = task$replicate,
    median_hvg_umi = task$median_hvg_umi,
    Cell_type = task$Cell_type,
    gene = target$gene,
    logFC = target$logFC,
    logCPM = target$logCPM,
    F = target$F,
    two_sided_pvalue = p_two_sided,
    one_sided_pvalue = p_one_sided,
    bh_qvalue_within_50 = q_value,
    detected = detected,
    stringsAsFactors = FALSE
  )
}

metrics <- do.call(rbind, metric_rows)
gene_results <- do.call(rbind, gene_rows)
metrics$Cell_type <- factor(metrics$Cell_type, levels = cell_types)
summary_rows <- aggregate(
  cbind(n_detected, median_hvg_umi) ~ sampling_rate_of_heldout_pool + Cell_type,
  metrics,
  function(x) c(mean = mean(x), sd = sd(x), min = min(x), max = max(x), median = median(x))
)
summary <- data.frame(
  sampling_rate_of_heldout_pool = summary_rows$sampling_rate_of_heldout_pool,
  Cell_type = summary_rows$Cell_type,
  median_hvg_umi = summary_rows$median_hvg_umi[, "median"],
  mean_detected = summary_rows$n_detected[, "mean"],
  sd_detected = summary_rows$n_detected[, "sd"],
  min_detected = summary_rows$n_detected[, "min"],
  max_detected = summary_rows$n_detected[, "max"]
)
summary$Cell_type <- factor(summary$Cell_type, levels = cell_types)

write.csv(metrics, file.path(output_dir, "23_edger_deg_discovery_counts.csv"), row.names = FALSE)
write.csv(summary, file.path(output_dir, "23_edger_deg_discovery_summary.csv"), row.names = FALSE)
write.csv(gene_results, gzfile(file.path(output_dir, "23_edger_marker_test_results.csv.gz")), row.names = FALSE)

combined <- ggplot() +
  geom_ribbon(
    data = summary,
    aes(median_hvg_umi, ymin = min_detected, ymax = max_detected, fill = Cell_type),
    alpha = 0.08, color = NA
  ) +
  geom_point(
    data = metrics,
    aes(median_hvg_umi, n_detected, color = Cell_type),
    alpha = 0.25, size = 1.7
  ) +
  geom_line(
    data = summary,
    aes(median_hvg_umi, mean_detected, color = Cell_type),
    linewidth = 1.05
  ) +
  geom_point(
    data = summary,
    aes(median_hvg_umi, mean_detected, color = Cell_type),
    size = 2.5, stroke = 0.6
  ) +
  scale_color_manual(values = colors, drop = FALSE) +
  scale_fill_manual(values = colors, drop = FALSE) +
  scale_x_continuous(limits = c(0, 455), expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(limits = c(0, 51), breaks = seq(0, 50, 10), expand = expansion(mult = c(0, 0))) +
  labs(
    title = "Reference-marker DEG discovery across RNA depth",
    subtitle = "Held-out donor-condition pseudobulks · edgeR quasi-likelihood · one-sided BH FDR < 0.05",
    x = "Median held-out UMI per cell within 2,000 HVGs",
    y = "Detected marker DEGs (out of 50)",
    caption = "Lines: mean of three thinning replicates · points: individual replicates · ribbons: replicate range",
    color = NULL, fill = NULL
  ) +
  theme_classic(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 17),
    legend.position = "top",
    legend.box.spacing = grid::unit(0, "pt"),
    panel.grid.major.y = element_line(color = "#E5E7EB", linewidth = 0.4),
    plot.caption = element_text(color = "#64748B", hjust = 0),
    plot.margin = margin(10, 12, 12, 16)
  )

faceted <- ggplot() +
  geom_ribbon(
    data = summary,
    aes(median_hvg_umi, ymin = min_detected, ymax = max_detected, fill = Cell_type),
    alpha = 0.12, color = NA
  ) +
  geom_point(
    data = metrics,
    aes(median_hvg_umi, n_detected, color = Cell_type),
    alpha = 0.28, size = 1.7
  ) +
  geom_line(
    data = summary,
    aes(median_hvg_umi, mean_detected, color = Cell_type),
    linewidth = 1.05
  ) +
  geom_point(
    data = summary,
    aes(median_hvg_umi, mean_detected, color = Cell_type),
    size = 2.5
  ) +
  facet_wrap(~ Cell_type, nrow = 2) +
  scale_color_manual(values = colors, guide = "none", drop = FALSE) +
  scale_fill_manual(values = colors, guide = "none", drop = FALSE) +
  scale_x_continuous(limits = c(0, 455), expand = expansion(mult = c(0, 0.01))) +
  scale_y_continuous(limits = c(0, 51), breaks = seq(0, 50, 10), expand = expansion(mult = c(0, 0))) +
  labs(
    title = "Reference-marker DEG discovery by cell type",
    subtitle = "Held-out donor-condition pseudobulks · edgeR quasi-likelihood · one-sided BH FDR < 0.05",
    x = "Median held-out UMI per cell",
    y = "Detected marker DEGs (out of 50)"
  ) +
  theme_classic(base_size = 11) +
  theme(
    plot.title = element_text(face = "bold", size = 17),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", size = 12),
    panel.grid.major.y = element_line(color = "#E5E7EB", linewidth = 0.4),
    panel.spacing = grid::unit(1.0, "lines"),
    plot.margin = margin(10, 12, 12, 18)
  )

ggsave(file.path(output_dir, "23_edger_deg_discovery_curves_combined.png"), combined,
       width = 9.2, height = 6.2, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "23_edger_deg_discovery_curves_combined.pdf"), combined,
       width = 9.2, height = 6.2, bg = "white")
ggsave(file.path(output_dir, "23_edger_deg_discovery_curves_faceted.png"), faceted,
       width = 12.2, height = 7.8, dpi = 300, bg = "white")
ggsave(file.path(output_dir, "23_edger_deg_discovery_curves_faceted.pdf"), faceted,
       width = 12.2, height = 7.8, bg = "white")

manifest <- list(
  analysis = "held-out recovery of reference-defined marker DEGs",
  estimator = paste0("edgeR ", as.character(packageVersion("edgeR")), " quasi-likelihood"),
  marker_panel = "50 unique reference-defined markers per cell type from step 20",
  design = "paired target-versus-rest pseudobulks with donor-condition stratum fixed effects",
  library_size = "all-gene held-out pseudobulk molecules; normalization factor fixed to one",
  direction = "positive target-minus-rest direction prespecified from reference molecules",
  multiple_testing = "BH correction separately within each fixed 50-marker cell-type panel",
  discovery_rule = "one-sided BH q < 0.05 and positive edgeR logFC",
  fdr_threshold = fdr_threshold,
  n_depths = 14,
  n_thinning_replicates = 3,
  heldout_only_testing = TRUE,
  reference_only_marker_selection = TRUE
)
write_json(manifest, file.path(output_dir, "23_manifest.json"), pretty = TRUE, auto_unbox = TRUE)
message("Saved edgeR DEG discovery curves to ", output_dir)
