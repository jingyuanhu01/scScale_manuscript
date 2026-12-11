#!/usr/bin/env Rscript
# Step 04: independent UMI/cell laws and centered batch law, all through scScale.
suppressPackageStartupMessages(library(scScale))
args<-commandArgs(TRUE);w<-normalizePath(args[1]);index<-as.integer(args[2])
reg<-read.delim(file.path(w,'inputs/methods.tsv'));stopifnot(index>=1,index<=nrow(reg))
m<-reg$method[index];dest<-file.path(w,'04_fit_models/results');dir.create(dest,recursive=TRUE,showWarnings=FALSE)
meta<-readRDS(file.path(w,'inputs/dogma',paste0(m,'_design.rds')))
write_tsv<-function(x,p)write.table(x,p,sep='\t',quote=FALSE,row.names=FALSE)
fits<-list();curves<-points<-scores<-parameters<-list();warnings<-character()
record<-function(f,z,axis,target,x_col,level_col=x_col,group='main') {
 key<-paste(group,axis,target,sep='_');fits[[key]]<<-f
 lo<-min(z[[x_col]]);hi<-max(z[[x_col]])
 xmax<-switch(axis,umi=5000,cell=if(group=='stratified')8000 else 1e5,batch=100)
 xx<-sort(unique(c(seq(lo,min(hi,xmax),length.out=250),seq(min(hi,xmax),xmax,length.out=150))))
 if(axis=='cell')xx<-sort(unique(c(exp(seq(log(lo),log(xmax),length.out=400)),hi)))
 curves[[key]]<<-data.frame(method=m,group=group,axis=axis,target=target,x=xx,I_fitted=as.numeric(predict(f,xx)),observed_min=lo,observed_max=hi)
 pts<-do.call(rbind,lapply(split(z,z[[level_col]]),function(b)data.frame(x=mean(b[[x_col]]),mean=mean(b$I_empirical),sd=if(nrow(b)>1)sd(b$I_empirical) else 0,replicates=nrow(b))))
 points[[key]]<<-cbind(data.frame(method=m,group=group,axis=axis,target=target),pts)
 scores[[key]]<<-cbind(data.frame(method=m,group=group,axis=axis,target=target),f$metrics)
 parameters[[key]]<<-data.frame(method=m,group=group,axis=axis,target=target,parameter=names(coef(f)),estimate=unname(coef(f)))
}
fitcall<-function(...)withCallingHandlers(scscale_empirical_fit(...),warning=function(e){warnings<<-c(warnings,conditionMessage(e));invokeRestart('muffleWarning')})
for(axis in c('umi','cell')) {
 z<-readRDS(file.path(w,'inputs/dogma',paste0(m,'_',axis,'.rds')))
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
# after_MI was scored after centering each native RNA representation within participant.
b<-read.delim(file.path(w,'inputs/batch_main_before_after.tsv'));b<-b[b$method==m,]
stopifnot(nrow(b)==110,all(is.finite(b$after_MI)),max(b$max_batch_mean_after)<1e-8)
b$I_empirical<-b$after_MI
f<-fitcall(b,'batch',x_col='n_participants',n_reference=10000,n_starts=24)
record(f,b,'batch','ADT','n_participants')
# Figure 2F: original fixed-batch cell experiment, independently refitted by stratum.
if(m=='pca') {
 z<-read.delim(file.path(w,'inputs/batch_stratified_cells.tsv'))
 for(B in sort(unique(z$n_participants))) {
  b<-z[z$n_participants==B,];b$n<-b$n_cells
  f<-fitcall(b,'cell');record(f,b,'cell',paste0('B=',B),'n',group='stratified')
 }
}
saveRDS(fits,file.path(dest,paste0(m,'.rds')))
for(n in c('curves','points','scores','parameters'))write_tsv(do.call(rbind,get(n)),file.path(dest,paste0(m,'_',n,'.tsv')))
writeLines(unique(warnings),file.path(dest,paste0(m,'_warnings.txt')))
writeLines(capture.output(sessionInfo()),file.path(dest,paste0(m,'_session.txt')))
cat('Completed',m,length(fits),'independent fits\n')
