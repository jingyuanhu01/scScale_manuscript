#!/usr/bin/env Rscript
# Check saved models against independently written manuscript Equations 2--4.
suppressPackageStartupMessages(library(scScale))
w<-normalizePath(commandArgs(TRUE)[1]);stopifnot(as.character(packageVersion('scScale'))=='0.2.1')
methods<-read.delim(file.path(w,'inputs/methods.tsv'))$method
jobs<-read.delim(file.path(w,'inputs/sensitivity/jobs.tsv'))
files<-c(file.path(w,'04_fit_models/results',paste0(methods,'.rds')),
 file.path(w,'04_fit_models/supplementary/results',paste0(jobs$method,'_rank_',jobs$rank,'.rds')),
 file.path(w,'04_fit_models/supplementary/results/batch_models.rds'))
count<-0L;out<-list()
for(path in files)for(f in readRDS(path)) {
 count<-count+1L;p<-coef(f)
 expected_names<-switch(f$axis,cell=c('I_infinity','C','A'),umi=c('I_infinity','C','A','D'),batch=c('I_B1','C','A'))
 stopifnot(identical(names(p),expected_names),all(is.finite(p)),p['C']>=0,p['A']>0,f$diagnostics$convergence==0)
 equation<-function(x)switch(f$axis,
  cell=p['I_infinity']-p['C']*log(1+p['A']/x),
  umi=p['I_infinity']-p['C']*log(1+p['A']/(x+p['D'])),
  batch=p['I_B1']-p['C']*log(1+p['A']*(x-1)))
 # log1p in implementation avoids cancellation near A=0; allow floating-point scale.
 x<-f$calibration$x; scale<-max(1,max(abs(f$calibration$I_fitted)))
 err<-max(abs(equation(x)-f$calibration$I_fitted))
 # Use stable algebra also for tiny-A limits where C can be very large.
 stable<-function(x)switch(f$axis,
  cell=p['I_infinity']-p['C']*log1p(p['A']/x),
  umi=p['I_infinity']-p['C']*log1p(p['A']/(x+p['D'])),
  batch=p['I_B1']-p['C']*log1p(p['A']*(x-1)))
 stopifnot(max(abs(stable(x)-f$calibration$I_fitted))<1e-10*scale)
 s<-f$scoring;pred<-stable(s$x);sst<-sum((s$I_mean-mean(s$I_mean))^2)
 r2<-1-sum((s$I_mean-pred)^2)/sst
 stopifnot(abs(r2-f$metrics$r_squared)<1e-9,abs(sqrt(mean((s$I_mean-pred)^2))-f$metrics$rmse)<1e-9)
 out[[count]]<-data.frame(file=basename(path),axis=f$axis,n_parameters=length(p),convergence=f$diagnostics$convergence,
 A_boundary=f$diagnostics$A_boundary,D_boundary=if(f$axis=='umi')f$diagnostics$D_boundary else NA,
 r_squared=f$metrics$r_squared,stable_prediction_error=max(abs(stable(x)-f$calibration$I_fitted)))
}
stopifnot(count==473)
write.table(do.call(rbind,out),file.path(w,'validation/equation_checks.tsv'),sep='\t',row.names=FALSE,quote=FALSE)
for(kind in c('curves','points','scores','parameters')) {
 z<-do.call(rbind,lapply(methods,function(m)read.delim(file.path(w,'04_fit_models/results',paste0(m,'_',kind,'.tsv')))))
 write.table(z,file.path(w,'04_fit_models/results',paste0('all_',kind,'.tsv')),sep='\t',quote=FALSE,row.names=FALSE)
}
cat('Verified 473 fits against manuscript equations, parameter counts, convergence and R2.\n')
