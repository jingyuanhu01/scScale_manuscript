#!/usr/bin/env Rscript
# 02 — Fixed evaluation split and 50 nested paired-cell sampling replicates.
# Cell-number scaling subsamples pairs for evaluation; it does not retrain encoders.
args<-commandArgs(TRUE)
if(length(args)<2L||length(args)>3L)stop('Usage: cell_replicates.R ORDERED_CELLS.txt OUTPUT.rds [RETAINED_METHOD_CELLS.txt]')
cells<-readLines(args[1]);stopifnot(length(cells)>6000L,!anyDuplicated(cells))
retained<-if(length(args)==3L)readLines(args[3]) else cells
stopifnot(!anyDuplicated(retained),all(retained %in% cells))
set.seed(20260811L)
split<-sample.int(length(cells));evaluation_design<-cells[split[seq_len(5000L)]];training_design<-cells[split[-seq_len(5000L)]]
evaluation_cells<-evaluation_design[evaluation_design %in% retained];training_cells<-training_design[training_design %in% retained]
stopifnot(length(evaluation_cells)>=1000L,length(training_cells)>=1000L)
design_permutations<-lapply(seq_len(50L),function(i)sample(training_design))
permutations<-lapply(design_permutations,function(x)x[x %in% training_cells])
grid<-c(250L,500L,1000L,2000L,4000L,8000L,12000L,16000L)
levels<-sort(unique(c(grid[grid<=length(training_cells)],length(training_cells))))
saveRDS(list(seed=20260811L,evaluation_cells=evaluation_cells,training_cells=training_cells,training_permutations=permutations,cell_counts=levels),args[2])
cat('Wrote 50 nested training permutations and',length(evaluation_cells),'fixed evaluation cells.\n')
