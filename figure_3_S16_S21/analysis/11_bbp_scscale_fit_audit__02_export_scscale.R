root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
.libPaths(c(file.path(root,'.rlib'),.libPaths()))
suppressPackageStartupMessages(library(scScale))
w<-file.path(root,'jingyuan/tcell_scscale_fit_audit_20261029')
old<-file.path(root,'jingyuan/tcell_rmt_phase_20261028')
dens<-getFromNamespace('scscale_mp_density','scScale')
quant<-getFromNamespace('scscale_mp_quantile_grid','scScale')
writeLines(capture.output(sessionInfo()),file.path(w,'provenance/R_session.txt'))
for(name in c('scscale_fit','scscale_fit_mp_iterative','scscale_mp_density','scscale_mp_quantile_grid','scscale_mp_goodness')){
 writeLines(capture.output(getFromNamespace(name,'scScale')),file.path(w,'provenance',paste0(name,'.R')))
}
writeLines(as.character(packageVersion('scScale')),file.path(w,'provenance/scscale_version.txt'))

m<-read.csv(file.path(old,'tables/matrix_manifest.csv'))
full<-read.csv(file.path(w,'tables/original_full_manifest.csv'))
stats<-list();spectra<-list();histories<-list();curves<-list();qqs<-list();verification<-list()
export<-function(row,fit,e,source,reused){
 b<-fit$bulk;h<-b$history[b$history$iteration==b$selected_iteration,,drop=FALSE]
 bulk<-sort(e[b$bulk_index]);pp<-ppoints(length(bulk))
 theory<-quant(c_X=b$c_X,prob=pp,tau2=b$tau2,grid_n=30000)
 hist<-b$history;hist$matrix_id<-row$matrix_id
 hist$n_above_edge<-vapply(hist$lambda_plus,function(edge) sum(e>edge),integer(1))
 histories[[row$matrix_id]]<<-hist
 selected<-seq_along(e)%in%b$spike_index
 spectra[[row$matrix_id]]<<-data.frame(matrix_id=row$matrix_id,rank=seq_along(e),eigenvalue=e,scscale_selected=selected,scscale_bulk=seq_along(e)%in%b$bulk_index,above_mp_edge=e>b$lambda_plus)
 # Use exactly the installed package's density and quantiles.
 xx<-seq(b$mp_lower,b$lambda_plus,length.out=2500)
 yy<-dens(xx,c_X=b$c_X,tau2=b$tau2)/min(1,1/b$c_X)
 curves[[row$matrix_id]]<<-data.frame(matrix_id=row$matrix_id,eigenvalue=xx,density=yy)
 qqs[[row$matrix_id]]<<-data.frame(matrix_id=row$matrix_id,probability=pp,mp_quantile=theory,empirical_quantile=bulk,relative_error=bulk/theory-1,log_error=log(bulk/theory))
 central<-pp>=.1&pp<=.9
 count<-sum(e>b$lambda_plus)
 stats[[row$matrix_id]]<<-data.frame(matrix_id=row$matrix_id,fraction=row$fraction,replicate=row$replicate,U=row$median_hvg_umi,n=row$n,p_original=row$p_original,p_positive=row$p_positive,
  zero_eigenvalues=row$p_original-row$p_positive,zero_umi_cells=row$zero_umi_cells,
  n_scscale=length(b$spike_index),n_above_edge=count,tau2=b$tau2,c=b$c_X,mp_lower=b$mp_lower,mp_upper=b$lambda_plus,
  qq_rmse_log=h$qq_rmse_log,ks=h$ks,support_fraction=h$support_fraction,
  below_support=sum(bulk<b$mp_lower),above_support=sum(bulk>b$lambda_plus),n_bulk=length(bulk),
  central_qq_rmse_log=sqrt(mean(log(bulk[central]/theory[central])^2)),
  edge_m2pct_count=sum(e>b$lambda_plus*.98),edge_p2pct_count=sum(e>b$lambda_plus*1.02),
  selected_below_edge=sum(selected & e<=b$lambda_plus),unselected_above_edge=sum(!selected & e>b$lambda_plus),
  selected_iteration=b$selected_iteration,stop_reason=b$stop_reason,reused=reused,fit_path=source)
}
for(i in seq_len(nrow(m))){
 row<-m[i,];path<-file.path(old,'intermediate',paste0(row$matrix_id,'_fit.rds'))
 e<-read.csv(file.path(old,'intermediate',paste0(row$matrix_id,'_spectrum.csv')))$eigenvalue
 fit<-readRDS(path)
 stopifnot(length(e)==row$p_positive,all(e>0),length(fit$bulk$bulk_index)+length(fit$bulk$spike_index)==length(e))
 export(row,fit,e,path,TRUE)
}
e<-read.csv(file.path(w,'tables/original_full_spectrum.csv'))$eigenvalue;e<-e[e>0]
fit<-scscale_fit(e,input='eigenvalues',n=full$n,p=full$p_positive,fit_umi=FALSE,mp_max_iter=500,mp_grid_n=30000)
fullpath<-file.path(w,'fits/original_full_scscale_fit.rds');saveRDS(fit,fullpath)
export(full,fit,e,fullpath,FALSE)
# Freshly refit three existing spectra: same installed API and same settings.
checkids<-c('f0.0100_r1','f0.2000_r1','f1.0000_r1')
checks<-parallel::mclapply(checkids,function(id){
 row<-m[m$matrix_id==id,];e<-read.csv(file.path(old,'intermediate',paste0(id,'_spectrum.csv')))$eigenvalue
 oldfit<-readRDS(file.path(old,'intermediate',paste0(id,'_fit.rds')))
 fresh<-scscale_fit(e,input='eigenvalues',n=row$n,p=row$p_positive,fit_umi=FALSE,mp_max_iter=500,mp_grid_n=30000)
 saveRDS(fresh,file.path(w,'fits',paste0(id,'_fresh_scscale_fit.rds')))
 data.frame(matrix_id=id,old_K=length(oldfit$bulk$spike_index),fresh_K=length(fresh$bulk$spike_index),edge_difference=fresh$bulk$lambda_plus-oldfit$bulk$lambda_plus,tau2_difference=fresh$bulk$tau2-oldfit$bulk$tau2)
},mc.cores=3)
write.csv(do.call(rbind,checks),file.path(w,'tables/fresh_refit_check.csv'),row.names=FALSE)
write.csv(do.call(rbind,stats),file.path(w,'tables/fit_diagnostics.csv'),row.names=FALSE)
for(pair in list(c('spectra','all_spectra.csv.gz'),c('histories','fit_histories.csv.gz'),c('curves','mp_density.csv.gz'),c('qqs','qq_quantiles.csv.gz'))){
 write.csv(do.call(rbind,get(pair[1])),gzfile(file.path(w,'tables',pair[2])),row.names=FALSE)
}
print(do.call(rbind,stats)[c('f0.0100_r1','f0.0500_r1','f0.2000_r1','f1.0000_r1','original_full'),c('U','p_positive','n_scscale','n_above_edge','qq_rmse_log','ks','support_fraction','selected_below_edge','unselected_above_edge')])
print(do.call(rbind,checks))
