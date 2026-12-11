# Reproduce the exact original scScale API, including its effective-rank behavior.
root <- '/n/holylabs/rongma_lab/Lab/scaling_law';work<-file.path(root,'jingyuan/figure3_scvi');base<-file.path(root,'jingyuan/figure3_final_audit/01_information_scaling/results/01_native_pipeline')
.libPaths(unique(c(Sys.getenv('SCSCALE_R_LIB'),file.path(root,'r_libs'),file.path(root,'.rlib'),.libPaths())))
suppressPackageStartupMessages(library(scScale))
read_rep <- function(path){d<-read.csv(gzfile(path),check.names=FALSE);x<-as.matrix(d[-1]);storage.mode(x)<-'double';x}
compute <- function(x,y,rank){scscale_empirical_mi(x=x,target=y,r=rank,input='representation',target_input='representation',center=TRUE,scale=FALSE,x_rank=rank,y_rank=rank,use_irlba=FALSE)}
old<-read.csv(file.path(base,'05_representation_information_scaling/05_all_representation_mi_points.csv'))
folders<-c(clustering='02_clustering_representations',pseudotime='03_pseudotime_representations',network='04_network_representations')
checks<-list()
for(task in names(folders)) {
 folder<-file.path(base,folders[[task]],'representations');x<-read_rep(file.path(folder,'umi_01_rep_01.csv.gz'));y<-read_rep(file.path(folder,'molecular_reference.csv.gz'));actual<-compute(x,y,nrow(x))
 # Explicit indexing avoids accidental capture of the task column in subset().
 expected<-old[old$task==task & old$view_id=='umi_01_rep_01',]
 checks[[task]]<-data.frame(task=task,stored_I_raw=expected$I_raw,recomputed_I_raw=actual$mi,requested_rank=nrow(x),r_eff=actual$r_eff,absolute_difference=abs(expected$I_raw-actual$mi))
}
checks<-do.call(rbind,checks);write.csv(checks,file.path(root,'jingyuan/figure3_scgpt_pretrained/legacy_mi_contract.csv'),row.names=FALSE)
# A difference is retained as evidence: equal singular values plus the original
# rank truncation can make the chosen subspace sensitive to the R/LAPACK build.

stopifnot(all(checks$absolute_difference < 1e-8))
