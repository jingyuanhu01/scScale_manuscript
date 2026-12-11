#!/usr/bin/env Rscript
# Merge independent sensitivity fits and fit the centered S15 batch scores.
suppressPackageStartupMessages(library(scScale))
w<-normalizePath(commandArgs(TRUE)[1]);dest<-file.path(w,'04_fit_models/supplementary/results')
jobs<-read.delim(file.path(w,'inputs/sensitivity/jobs.tsv'))
write_tsv<-function(z,p)write.table(z,file.path(dest,p),sep='\t',quote=FALSE,row.names=FALSE)
all<-list()
for(type in c('curves','points','scores','parameters')) {
 all[[type]]<-do.call(rbind,lapply(seq_len(nrow(jobs)),function(i)read.delim(file.path(dest,paste0(jobs$method[i],'_rank_',jobs$rank[i],'_',type,'.tsv')))))
 write_tsv(all[[type]],paste0('dogma_',type,'.tsv'))
}
stopifnot(nrow(all$scores)==176,all(is.finite(all$curves$I_fitted)))
if('--dogma-only' %in% commandArgs(TRUE))quit(status=0)
z<-read.delim(file.path(w,'inputs/sensitivity/batch_centered_scores.tsv'))
stopifnot(nrow(z)==2420,!anyDuplicated(z[,c('method','scoring_rank','manifest_index')]),
 max(z$baseline_abs_error)<1e-4,max(z$main_rank10_abs_error,na.rm=TRUE)<1e-5,max(z$max_batch_mean_after)<1e-8)
write_tsv(z,'batch_centered_scores.tsv')
fits<-curves<-points<-scores<-parameters<-diagnostics<-list()
value<-function(x)if(is.null(x))NA else x
diagnose<-function(f,m,rank,target)data.frame(method=m,scoring_rank=rank,axis=f$axis,target=target,
 convergence=f$diagnostics$convergence,asymptote_boundary=value(f$diagnostics$asymptote_boundary),
 asymptote_identified=value(f$diagnostics$asymptote_identified),cell_B_boundary=value(f$diagnostics$B_boundary),
 batch_A_identified=value(f$diagnostics$A_B_identified))
for(i in seq_len(nrow(jobs))) {
 m<-jobs$method[i];rank<-jobs$rank[i];stem<-paste(m,rank,sep='_')
 b<-z[z$method==m & z$scoring_rank==rank,];stopifnot(nrow(b)==110)
 f<-scscale_empirical_fit(b,'batch',x_col='n_participants',n_reference=10000,n_starts=24)
 parameters[[stem]]<-data.frame(method=m,scoring_rank=rank,axis='batch',target='ADT',parameter=names(coef(f)),estimate=unname(coef(f)))
 fits[[stem]]<-f;x<-seq(min(b$n_participants),max(b$n_participants),length.out=400)
 curves[[stem]]<-data.frame(method=m,scoring_rank=rank,axis='batch',target='ADT',x=x,I_fitted=as.numeric(predict(f,x)),observed_min=min(x),observed_max=max(x))
 pts<-do.call(rbind,lapply(split(b,b$n_participants),function(a)data.frame(x=a$n_participants[1],mean=mean(a$I_empirical),sd=sd(a$I_empirical),replicates=nrow(a))))
 points[[stem]]<-cbind(data.frame(method=m,scoring_rank=rank,axis='batch',target='ADT'),pts)
 scores[[stem]]<-cbind(data.frame(method=m,scoring_rank=rank,axis='batch',target='ADT'),f$metrics)
 diagnostics[[stem]]<-diagnose(f,m,rank,'ADT')
}
saveRDS(fits,file.path(dest,'batch_models.rds'))
for(n in c('curves','points','scores','parameters'))write_tsv(do.call(rbind,get(n)),paste0('batch_',n,'.tsv'))
for(i in seq_len(nrow(jobs))) {
 fs<-readRDS(file.path(dest,paste0(jobs$method[i],'_rank_',jobs$rank[i],'.rds')))
 for(k in names(fs)) {
  f<-fs[[k]];diagnostics[[paste(i,k)]]<-diagnose(f,jobs$method[i],jobs$rank[i],sub('^main_[^_]+_','',k))
 }
}
d<-do.call(rbind,diagnostics);write_tsv(d,'convergence.tsv');stopifnot(nrow(d)==198,all(d$convergence==0))
writeLines(capture.output(sessionInfo()),file.path(dest,'session.txt'))
cat('Validated 176 independent UMI/cell fits and 22 centered batch fits.\n')
