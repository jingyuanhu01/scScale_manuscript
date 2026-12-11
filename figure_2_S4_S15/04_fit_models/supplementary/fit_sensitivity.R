#!/usr/bin/env Rscript
# Step 04/S13-S14: independent UMI/cell fits at each scoring dimension.
suppressPackageStartupMessages(library(scScale))
args<-commandArgs(TRUE);w<-normalizePath(args[1]);index<-as.integer(args[2])
reg<-read.delim(file.path(w,'inputs/sensitivity/jobs.tsv'));stopifnot(index>=1,index<=nrow(reg))
m<-reg$method[index];rank<-reg$rank[index];stem<-paste0(m,'_rank_',rank);dest<-file.path(w,'04_fit_models/supplementary/results');dir.create(dest,recursive=TRUE,showWarnings=FALSE)
meta<-readRDS(file.path(w,'inputs/dogma',paste0(stem,'_design.rds')))
write_tsv<-function(x,p)write.table(x,p,sep='\t',quote=FALSE,row.names=FALSE)
fits<-list();curves<-points<-scores<-parameters<-list();warnings<-character()
record<-function(f,z,axis,target,x_col,level_col=x_col,group='main') {
 key<-paste(group,axis,target,sep='_');fits[[key]]<<-f
 lo<-min(z[[x_col]]);hi<-max(z[[x_col]])
 xmax<-switch(axis,umi=5000,cell=if(group=='stratified')8000 else 1e5,batch=100)
 xx<-sort(unique(c(seq(lo,min(hi,xmax),length.out=250),seq(min(hi,xmax),xmax,length.out=150))))
 if(axis=='cell')xx<-sort(unique(c(exp(seq(log(100),log(xmax),length.out=400)),hi)))
 curves[[key]]<<-data.frame(method=m,scoring_rank=rank,group=group,axis=axis,target=target,x=xx,I_fitted=as.numeric(predict(f,xx)),observed_min=lo,observed_max=hi)
 pts<-do.call(rbind,lapply(split(z,z[[level_col]]),function(b)data.frame(x=mean(b[[x_col]]),mean=mean(b$I_empirical),sd=if(nrow(b)>1)sd(b$I_empirical) else 0,replicates=nrow(b))))
 points[[key]]<<-cbind(data.frame(method=m,scoring_rank=rank,group=group,axis=axis,target=target),pts)
 scores[[key]]<<-cbind(data.frame(method=m,scoring_rank=rank,group=group,axis=axis,target=target),f$metrics)
 parameters[[key]]<<-data.frame(method=m,scoring_rank=rank,group=group,axis=axis,target=target,parameter=names(coef(f)),estimate=unname(coef(f)))
}
fitcall<-function(...)withCallingHandlers(scscale_empirical_fit(...),warning=function(e){warnings<<-c(warnings,conditionMessage(e));invokeRestart('muffleWarning')})
for(axis in c('umi','cell')) {
 z<-readRDS(file.path(w,'inputs/dogma',paste0(stem,'_',axis,'.rds')))
 for(task in c('ADT','ATAC','CellType','Stimulation')) {
  b<-z[z$target==task,]
  if(axis=='umi') {
   f<-fitcall(b,'umi',level_col='rho',d=meta$method_rank$effective_dimension,
     n_reference=meta$design$umi_n_reference,n_starts=30,
     seed=20260822L+match(task,c('ADT','ATAC','Stimulation','CellType')),control=list(maxit=10000))
   record(f,b,axis,task,'U','rho')
  } else {
   stopifnot(length(unique(b$U))==1)
   f<-fitcall(b,'cell');record(f,b,axis,task,'n')
  }
 }
}
saveRDS(fits,file.path(dest,paste0(stem,'.rds')))
for(n in c('curves','points','scores','parameters'))write_tsv(do.call(rbind,get(n)),file.path(dest,paste0(stem,'_',n,'.tsv')))
writeLines(unique(warnings),file.path(dest,paste0(stem,'_warnings.txt')))
writeLines(capture.output(sessionInfo()),file.path(dest,paste0(stem,'_session.txt')))
cat('Completed',m,length(fits),'independent fits\n')
