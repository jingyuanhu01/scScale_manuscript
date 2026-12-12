root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
work <- file.path(root,'jingyuan/figure3_scgpt_pretrained')
store <- '/n/lab_storage/rongma_lab/Lab/jingyuan/figure3_scgpt_pretrained/outputs/native'
.libPaths(unique(c(Sys.getenv('SCSCALE_R_LIB'),file.path(root,'r_libs'),file.path(root,'.rlib'),.libPaths())))
suppressPackageStartupMessages({library(scScale);library(jsonlite)})
read_rep <- function(path){d<-read.csv(gzfile(path),check.names=FALSE);x<-as.matrix(d[-1]);storage.mode(x)<-'double';x}
compute <- function(x,y,rank){scscale_empirical_mi(x=x,target=y,r=rank,input='representation',target_input='representation',center=TRUE,scale=FALSE,x_rank=rank,y_rank=rank,use_irlba=FALSE)}
points<-read.csv(file.path(work,'information_inputs.csv'));refs<-list()
for(task in unique(points$task))refs[[task]]<-read_rep(file.path(store,'molecular_reference',paste0(task,'_representation.csv.gz')))
for(i in seq_len(nrow(points))){
 row<-points[i,];x<-read_rep(file.path(store,row$view_id,paste0(row$task,'_representation.csv.gz')));y<-refs[[row$task]];a<-compute(x,y,row$rank)
 set.seed(20260819L+match(row$task,c('latent','clustering','pseudotime','network'))*1000003L+i)
 null<-replicate(20,{p<-y[,sample.int(ncol(y)),drop=FALSE];colnames(p)<-colnames(x);compute(x,p,row$rank)$mi})
 points$I_raw[i]<-a$mi;points$I_null_mean[i]<-mean(null);points$I_null_sd[i]<-sd(null);points$I_empirical[i]<-max(0,a$mi-mean(null));points$r_eff[i]<-a$r_eff
 if(i%%10==0)cat('MI',i,'of',nrow(points),'\n')
}
write.csv(points,file.path(work,'information.csv'),row.names=FALSE)
curves<-list();parameters<-list();diagnostics<-list()
for(task_name in unique(points$task)){
 d<-subset(points,task==task_name);d$U_realized<-d$U;d$U<-ave(d$U,d$depth_index,FUN=median);d$calibration_axis<-ifelse(d$sampling_rate==1,'both','umi');d$n<-d$n_entities;d$d<-d$rank
 class(d)<-c('scscale_representation_mi_grid','data.frame');attr(d,'representation_metadata')<-list(d=unique(d$rank),n_reference=unique(d$n),U_reference=max(d$U),reference_view_id=d$view_id[d$sampling_rate==1],design='umi_only_disjoint_molecular_views',target_input='representation')
 fit<-tryCatch(scscale_effective_fit(data=d,weighting='inverse_variance',n_starts=20L,seed=20260819L,I_infinity_max_factor=2),error=function(e)e)
 if(inherits(fit,'error')){diagnostics[[task_name]]<-list(status='failed',reason=conditionMessage(fit));next}
 c<-predict(fit,newdata=data.frame(U=seq(0,max(d$U),length.out=500),n=unique(d$n)),type='all');c$task<-task_name;curves[[task_name]]<-c
 parameters[[task_name]]<-data.frame(task=task_name,parameter=names(coef(fit)),estimate=unname(coef(fit)));diagnostics[[task_name]]<-list(status='fitted',rmse=fit$metrics$rmse,convergence=fit$optimization$convergence,asymptote_at_upper_bound=unname(coef(fit)['I_infinity'])>=2*max(d$I_empirical)*(1-1e-6))
 saveRDS(fit,file.path(work,paste0(task_name,'_fit.rds')))
}
stopifnot(length(curves)==4)
write.csv(do.call(rbind,curves),file.path(work,'curves.csv'),row.names=FALSE);write.csv(do.call(rbind,parameters),file.path(work,'fit_parameters.csv'),row.names=FALSE);write_json(diagnostics,file.path(work,'fit_diagnostics.json'),pretty=TRUE,auto_unbox=TRUE)
