#!/usr/bin/env Rscript
# 04 — Fit every Figure 2 and S4–S15 model from the bundled scores.
suppressPackageStartupMessages(library(scScale))
stopifnot(as.character(packageVersion('scScale'))=='0.2.1')
self<-sub('^--file=','',grep('^--file=',commandArgs(FALSE),value=TRUE)[1])
w<-normalizePath(file.path(dirname(self),'..'))
run<-function(script,...) {
 status<-system2(file.path(R.home('bin'),'Rscript'),shQuote(c(file.path(w,script),w,...)))
 if(status!=0)stop('Failed: ',script)
}
for(i in seq_len(nrow(read.delim(file.path(w,'inputs/methods.tsv')))))run('04_fit_models/fit_figure2.R',as.character(i))
for(m in read.delim(file.path(w,'inputs/methods.tsv'))$method) {
 fits<-readRDS(file.path(w,'04_fit_models/results',paste0(m,'.rds')))
 stopifnot(all(vapply(fits,function(f)f$diagnostics$convergence==0 && all(is.finite(coef(f))),logical(1))))
}
for(kind in c('curves','points','scores','parameters')) {
 methods<-read.delim(file.path(w,'inputs/methods.tsv'))$method
 z<-do.call(rbind,lapply(methods,function(m)read.delim(file.path(w,'04_fit_models/results',paste0(m,'_',kind,'.tsv')))))
 write.table(z,file.path(w,'04_fit_models/results',paste0('all_',kind,'.tsv')),sep='\t',quote=FALSE,row.names=FALSE)
}
for(i in seq_len(nrow(read.delim(file.path(w,'inputs/sensitivity/jobs.tsv')))))run('04_fit_models/supplementary/fit_sensitivity.R',as.character(i))
run('04_fit_models/supplementary/finish.R')
run('validation/verify_equations.R')
cat('Completed 275 Figure 2 fits and 198 supplementary sensitivity fits.\n')
