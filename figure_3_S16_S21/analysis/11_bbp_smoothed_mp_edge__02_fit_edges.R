root<-'/n/holylabs/rongma_lab/Lab/scaling_law'
.libPaths(c(file.path(root,'.rlib'),.libPaths()))
suppressPackageStartupMessages(library(scScale))
w<-file.path(root,'jingyuan/tcell_smoothed_mp_edge_20261029')
old<-file.path(root,'jingyuan/tcell_scscale_fit_audit_20261029')
m<-read.csv(file.path(w,'tables/matrix_manifest.csv'))
cache_fits<-identical(Sys.getenv('TCELL_CACHE_FITS'),'1')
writeLines(capture.output(sessionInfo()),file.path(w,'provenance/R_session.txt'))
writeLines(as.character(packageVersion('scScale')),file.path(w,'provenance/scscale_version.txt'))
fitone<-function(i){
 r<-m[i,];path<-file.path(w,'fits',paste0(r$matrix_id,'.rds'))
 e<-read.csv(file.path(w,'intermediate',paste0(r$matrix_id,'_spectrum.csv')))$eigenvalue
 if(r$matrix_id=='original_full'){
  fit<-readRDS(file.path(old,'fits/original_full_scscale_fit.rds'))
 }else if(file.exists(path)){
  fit<-readRDS(path)
 }else{
  fit<-scscale_fit(e,input='eigenvalues',n=r$n,p=length(e),fit_umi=FALSE,mp_max_iter=500,mp_grid_n=30000)
  if(cache_fits)saveRDS(fit,path)
 }
 b<-fit$bulk;h<-b$history[b$history$iteration==b$selected_iteration,]
 out<-cbind(r,data.frame(native_K=length(b$spike_index),raw_edge=b$lambda_plus,raw_tau2=b$tau2,c_X=b$c_X,raw_edge_count=sum(e>b$lambda_plus),native_qq_rmse_log=h$qq_rmse_log))
 cat(r$matrix_id,' edge=',b$lambda_plus,' K=',length(b$spike_index),'\n');flush.console()
 out
}
ans<-parallel::mclapply(seq_len(nrow(m)),fitone,mc.cores=8)
stopifnot(all(vapply(ans,is.data.frame,logical(1))))
write.csv(do.call(rbind,ans),file.path(w,'tables/raw_edge_fits.csv'),row.names=FALSE)
