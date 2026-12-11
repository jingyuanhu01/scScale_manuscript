# Predict from saved fits only: never refit or alter observed scores.
suppressPackageStartupMessages(library(scScale))
w<-normalizePath(commandArgs(TRUE)[1]);out<-file.path(w,'05_generate_plots/plot_data');dir.create(out,recursive=TRUE,showWarnings=FALSE)
reg<-read.delim(file.path(w,'inputs/methods.tsv'));cv<-list();pca_obs<-pca_meta<-list()
for(m in reg$method) {
 z<-read.delim(file.path(w,'04_fit_models/results',paste0(m,'_curves.tsv')))
 fits<-readRDS(file.path(w,'04_fit_models/results',paste0(m,'.rds')))
 for(group in unique(z$group))for(axis in unique(z$axis[z$group==group]))for(target in unique(z$target[z$group==group & z$axis==axis])) {
  b<-z[z$group==group & z$axis==axis & z$target==target,]
  f<-fits[[paste(group,axis,target,sep='_')]]
  if(axis=='cell') {
   xx<-sort(unique(c(exp(seq(log(100),log(max(b$x)),length.out=600)),100,b$observed_min[1],b$observed_max[1])))
   b<-data.frame(method=m,group=group,axis=axis,target=target,x=xx,I_fitted=as.numeric(predict(f,xx)),observed_min=b$observed_min[1],observed_max=b$observed_max[1])
  }
  cv[[paste(m,group,axis,target)]]<-b
 }
 if(m=='pca')for(axis in c('umi','cell')) {
  f<-fits[[paste('main',axis,'ADT',sep='_')]]
  o<-readRDS(file.path(w,'inputs/dogma',paste0(m,'_',axis,'.rds')));o<-o[o$target=='ADT',]
  x<-o[[if(axis=='umi')'U' else 'n']];ceiling<-unname(coef(f)['I_infinity'])
  stopifnot(is.finite(ceiling),ceiling>0)
  pca_obs[[axis]]<-data.frame(axis=axis,x=x,I_empirical=o$I_empirical,I_normalized=o$I_empirical/ceiling)
  pca_meta[[axis]]<-data.frame(axis=axis,ceiling=ceiling,observed_min=min(x),observed_max=max(x),I_star=as.numeric(predict(f,max(x)))/ceiling)
 }
}
write_tsv<-function(z,p)write.table(z,file.path(out,p),sep='\t',quote=FALSE,row.names=FALSE)
curves<-do.call(rbind,cv);stopifnot(all(is.finite(curves$I_fitted)),min(curves$x[curves$axis=='cell'])==100)
write_tsv(curves,'extended_curves.tsv');write_tsv(do.call(rbind,pca_obs),'pca_adt_observations.tsv');write_tsv(do.call(rbind,pca_meta),'pca_adt_metadata.tsv')
