root<-'/n/holylabs/rongma_lab/Lab/scaling_law'
.libPaths(c(file.path(root,'.rlib'),.libPaths()))
suppressPackageStartupMessages(library(scScale))
w<-file.path(root,'jingyuan/tcell_smoothed_mp_edge_20261029')
old<-file.path(root,'jingyuan/tcell_scscale_fit_audit_20261029')
d<-read.csv(file.path(w,'tables/raw_edge_fits.csv'))
quant<-getFromNamespace('scscale_mp_quantile_grid','scScale')
dens<-getFromNamespace('scscale_mp_density','scScale')
groups<-split(d,d$target_umi)
g<-do.call(rbind,lapply(groups,function(z)data.frame(target_umi=z$target_umi[1],U=mean(z$U),U_min=min(z$U),U_max=max(z$U),replicates=nrow(z),log_edge_median=median(log(z$raw_edge)),raw_edge_mean=mean(z$raw_edge),raw_edge_sd=sd(z$raw_edge))))
g<-g[order(g$U),];rownames(g)<-NULL
x<-log(g$U);y<-g$log_edge_median
dfs<-seq(3,8,by=.5)
loss<-sapply(dfs,function(df)vapply(seq_along(x),function(i){
 fit<-smooth.spline(x[-i],y[-i],df=df,all.knots=TRUE)
 (y[i]-predict(fit,x[i])$y)^2
},numeric(1)))
cv<-data.frame(df=dfs,mse=colMeans(loss),se=apply(loss,2,sd)/sqrt(length(x)))
best<-which.min(cv$mse);limit<-cv$mse[best]+cv$se[best]
chosen<-which(cv$mse<=limit)[1]
model<-smooth.spline(x,y,df=dfs[chosen],all.knots=TRUE)
minimum_model<-smooth.spline(x,y,df=dfs[best],all.knots=TRUE)
saveRDS(model,file.path(w,'fits/smoothed_edge_spline.rds'))
cv$selected_1se<-seq_len(nrow(cv))==chosen;cv$minimum_cv<-seq_len(nrow(cv))==best
write.csv(cv,file.path(w,'tables/smoothing_cross_validation.csv'),row.names=FALSE)
write.csv(data.frame(target_umi=g$target_umi,loss),file.path(w,'tables/smoothing_heldout_losses.csv'),row.names=FALSE)
g$smooth_edge<-exp(predict(model,x)$y)
write.csv(g,file.path(w,'tables/edge_depth_summary.csv'),row.names=FALSE)
u<-exp(seq(log(45),log(881),length.out=600))
write.csv(data.frame(U=u,smooth_edge=exp(predict(model,log(u))$y),minimum_cv_edge=exp(predict(minimum_model,log(u))$y)),file.path(w,'tables/smooth_edge_curve.csv'),row.names=FALSE)
d$smooth_edge<-exp(predict(model,log(d$U))$y)
d$minimum_cv_edge<-exp(predict(minimum_model,log(d$U))$y)
d$smooth_tau2<-d$smooth_edge/(1+sqrt(d$c_X))^2
spectra<-list()
for(i in seq_len(nrow(d))){
 e<-read.csv(file.path(w,'intermediate',paste0(d$matrix_id[i],'_spectrum.csv')))$eigenvalue
 d$smooth_spike_count[i]<-sum(e>d$smooth_edge[i])
 d$minimum_cv_spike_count[i]<-sum(e>d$minimum_cv_edge[i])
 spectra[[i]]<-data.frame(matrix_id=d$matrix_id[i],rank=seq_along(e),eigenvalue=e,above_smoothed_edge=e>d$smooth_edge[i])
}
write.csv(d,file.path(w,'tables/spike_counts.csv'),row.names=FALSE)
write.csv(do.call(rbind,spectra),gzfile(file.path(w,'tables/dense_spectra.csv.gz')),row.names=FALSE)

# Four pre-specified displayed spectra; first three were not used to train the edge curve.
a<-read.csv(file.path(old,'tables/fit_diagnostics.csv'))
all_s<-read.csv(gzfile(file.path(old,'tables/all_spectra.csv.gz')))
ids<-c('f0.1000_r1','f0.2000_r1','f1.0000_r1','original_full')
a<-a[match(ids,a$matrix_id),];stopifnot(!anyNA(a$matrix_id))
astat<-list();aspec<-list();qqs<-list();curves<-list()
for(i in seq_len(nrow(a))){
 r<-a[i,];e<-all_s$eigenvalue[all_s$matrix_id==r$matrix_id]
 edge<-exp(predict(model,log(r$U))$y);tau<-edge/(1+sqrt(r$c))^2
 lower<-tau*(1-sqrt(r$c))^2
 spike<-e>edge;bulk<-sort(e[!spike]);pp<-ppoints(length(bulk))
 q<-quant(c_X=r$c,prob=pp,tau2=tau,grid_n=30000)
 central<-pp>=.1&pp<=.9
 astat[[i]]<-data.frame(matrix_id=r$matrix_id,U=r$U,n=r$n,p_positive=r$p_positive,zero_eigenvalues=r$zero_eigenvalues,
  c_X=r$c,native_K=r$n_scscale,raw_edge=r$mp_upper,raw_edge_count=r$n_above_edge,
  smooth_edge=edge,smooth_tau2=tau,mp_lower=lower,smooth_spike_count=sum(spike),n_bulk=length(bulk),
  qq_rmse_log=sqrt(mean(log(bulk/q)^2)),central_qq_rmse_log=sqrt(mean(log(bulk[central]/q[central])^2)),
  below_mp_lower=sum(bulk<lower),native_qq_rmse_log=r$qq_rmse_log)
 aspec[[i]]<-data.frame(matrix_id=r$matrix_id,rank=seq_along(e),eigenvalue=e,above_smoothed_edge=spike)
 qqs[[i]]<-data.frame(matrix_id=r$matrix_id,probability=pp,mp_quantile=q,empirical_quantile=bulk)
 xx<-seq(lower,edge,length.out=3000)
 curves[[i]]<-data.frame(matrix_id=r$matrix_id,eigenvalue=xx,density=dens(xx,c_X=r$c,tau2=tau)/min(1,1/r$c))
}
write.csv(do.call(rbind,astat),file.path(w,'tables/four_level_diagnostics.csv'),row.names=FALSE)
write.csv(do.call(rbind,aspec),gzfile(file.path(w,'tables/four_level_spectra.csv.gz')),row.names=FALSE)
write.csv(do.call(rbind,qqs),gzfile(file.path(w,'tables/four_level_qq.csv.gz')),row.names=FALSE)
write.csv(do.call(rbind,curves),gzfile(file.path(w,'tables/four_level_density.csv.gz')),row.names=FALSE)
writeLines(c(paste('Selected requested df:',dfs[chosen]),paste('Achieved df:',model$df),paste('Minimum-CV requested df:',dfs[best]),paste('Minimum CV MSE:',cv$mse[best]),paste('One-SE threshold:',limit),
 'Fit: cubic smoothing spline of log(MP upper edge) against log(observed median HVG UMI), applied to depth-wise median log edges, with equal depth weights.',
 'Selection: leave-one-depth-out cross-validation; smallest df within one standard error of minimum loss; candidates df=3,3.5,...,8.',
 'Spikes: exact count of positive observed eigenvalues exceeding the smoothed upper edge; no smoothing or monotonic constraint on counts.',
 'QQ model: retain each matrix aspect ratio p_positive/n, set tau2 = smooth_edge/(1+sqrt(c))^2, assess non-spike positive eigenvalues.'),file.path(w,'provenance/smoothing_method.txt'))
print(cv);print(do.call(rbind,astat))
