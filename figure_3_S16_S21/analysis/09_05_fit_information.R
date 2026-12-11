#!/usr/bin/env Rscript
root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
work <- file.path(root,'jingyuan/figure3_scvi')
.libPaths(unique(c(Sys.getenv('SCSCALE_R_LIB'),file.path(root,'r_libs'),file.path(root,'.rlib'),.libPaths())))
suppressPackageStartupMessages({library(scScale);library(jsonlite)})
raw <- read.csv(gzfile(file.path(work,'01_information_scaling/information_points.csv.gz')))
raw <- subset(raw,cohort=='native' & design=='scaling' & target=='scvi_reference')
curves <- list();parameters <- list();diagnostics <- list()
for (task_name in unique(raw$task)) {
 d <- subset(raw,task==task_name)
 # Training seeds are repeated fits of one measurement, not molecular replicates.
 points <- aggregate(I_empirical~view_id+depth_index+sampling_rate+umi_replicate+U+rank+n_entities,d,mean)
 points$U_realized <- points$U
 points$U <- ave(points$U,points$depth_index,FUN=median)
 points$calibration_axis <- ifelse(points$sampling_rate==1,'both','umi')
 points$n <- points$n_entities;points$d <- points$rank
 class(points)<-c('scscale_representation_mi_grid','data.frame')
 attr(points,'representation_metadata')<-list(d=unique(points$rank),n_reference=unique(points$n),U_reference=max(points$U),reference_view_id=points$view_id[points$sampling_rate==1],design='umi_only_disjoint_molecular_views',target_input='representation')
 fit <- tryCatch(scscale_effective_fit(data=points,weighting='inverse_variance',n_starts=20L,seed=20260819L,I_infinity_max_factor=2),error=function(e)e)
 if(inherits(fit,'error')) {diagnostics[[task_name]]<-list(status='fit_failed',reason=conditionMessage(fit));next}
 curve <- predict(fit,newdata=data.frame(U=seq(0,max(points$U),length.out=500),n=unique(points$n)),type='all');curve$task<-task_name;curves[[task_name]]<-curve
 parameters[[task_name]]<-data.frame(task=task_name,parameter=names(coef(fit)),estimate=unname(coef(fit)),rmse=fit$metrics$rmse,mae=fit$metrics$mae,I_infinity_identified=fit$I_infinity_identified,I_infinity_boundary=fit$I_infinity_boundary,convergence=fit$optimization$convergence)
 diagnostics[[task_name]]<-list(status='fitted',rmse=fit$metrics$rmse,mae=fit$metrics$mae,I_infinity_identified=fit$I_infinity_identified,I_infinity_boundary=fit$I_infinity_boundary,convergence=fit$optimization$convergence,relative_rmse=fit$metrics$rmse/max(diff(range(points$I_empirical)),1e-8))
 saveRDS(fit,file.path(work,'01_information_scaling',paste0(task_name,'_fit.rds')))
}
if(length(curves))write.csv(do.call(rbind,curves),file.path(work,'01_information_scaling/fitted_curves.csv'),row.names=FALSE)
if(length(parameters))write.csv(do.call(rbind,parameters),file.path(work,'01_information_scaling/fit_parameters.csv'),row.names=FALSE)
write_json(diagnostics,file.path(work,'01_information_scaling/fit_diagnostics.json'),pretty=TRUE,auto_unbox=TRUE)
