root<-'/n/holylabs/rongma_lab/Lab/scaling_law'
old<-file.path(root,'jingyuan/tcell_smoothed_mp_edge_20261029')
w<-file.path(root,'jingyuan/tcell_conservative_mp_edge_20261105')
d<-read.csv(file.path(old,'tables/raw_edge_fits.csv'))
g<-do.call(rbind,lapply(split(d,d$target_umi),function(z)data.frame(target_umi=z$target_umi[1],U=mean(z$U),n_replicates=nrow(z),log_edge_median=median(log(z$raw_edge)))))
g<-g[order(g$U),];rownames(g)<-NULL
stopifnot(nrow(d)==131,nrow(g)==27,all(g$n_replicates[g$target_umi<881]==5),g$n_replicates[g$target_umi==881]==1)
x<-log(g$U);y<-g$log_edge_median;dfs<-seq(3,8,by=.5)
loss<-sapply(dfs,function(df)vapply(seq_along(x),function(i){
 f<-smooth.spline(x[-i],y[-i],df=df,all.knots=TRUE)
 (y[i]-predict(f,x[i])$y)^2
},numeric(1)))
cv<-data.frame(df=dfs,mse=colMeans(loss),se=apply(loss,2,sd)/sqrt(length(x)))
best<-which.min(cv$mse);chosen<-which(cv$mse<=cv$mse[best]+cv$se[best])[1]
fit<-smooth.spline(x,y,df=dfs[chosen],all.knots=TRUE)
cv$selected<-seq_len(nrow(cv))==chosen;cv$minimum_cv<-seq_len(nrow(cv))==best
margin<-.02
evaluate<-function(u){edge<-exp(predict(fit,log(u))$y);data.frame(U=u,smooth_mp_edge=edge,conservative_cutoff=(1+margin)*edge)}
curve<-evaluate(exp(seq(log(45),log(881),length.out=600)))
g$smooth_mp_edge<-evaluate(g$U)$smooth_mp_edge;g$conservative_cutoff<-(1+margin)*g$smooth_mp_edge
d$smooth_mp_edge<-evaluate(d$U)$smooth_mp_edge;d$conservative_cutoff<-(1+margin)*d$smooth_mp_edge
saveRDS(fit,file.path(w,'model/smoothed_mp_edge.rds'))
write.csv(curve,file.path(w,'tables/edge_curve.csv'),row.names=FALSE)
write.csv(g,file.path(w,'tables/edge_depth_summary.csv'),row.names=FALSE)
write.csv(d,file.path(w,'tables/matrix_edges.csv'),row.names=FALSE)
write.csv(cv,file.path(w,'tables/smoothing_cross_validation.csv'),row.names=FALSE)
write.csv(data.frame(target_umi=g$target_umi,loss),file.path(w,'tables/heldout_depth_losses.csv'),row.names=FALSE)
write.csv(evaluate(c(45,89,441,881)),file.path(w,'tables/four_display_depth_edges.csv'),row.names=FALSE)
previous<-readRDS(file.path(old,'fits/smoothed_edge_spline.rds'))
error<-max(abs(exp(predict(previous,log(curve$U))$y)-curve$smooth_mp_edge))
stopifnot(error<1e-10)
writeLines(c(paste('Requested df:',dfs[chosen]),paste('Achieved df:',fit$df),paste('Refit difference versus prior smooth edge:',error),
 'Predictor: log observed median HVG UMI; response: depth-wise median log native scScale MP edge; equal weights across depths.',
 'Smoothing: smallest df within one standard error of the minimum leave-one-depth-out mean squared error; candidates 3,3.5,...,8.',
 'Conservative spike rule: observed eigenvalue strictly exceeds 1.02 times the smoothed MP upper edge.',
 'The 2% margin is an explicit conservative separation rule, not a confidence bound, significance level, or FDR threshold.'),file.path(w,'provenance/fit_method.txt'))
writeLines(capture.output(sessionInfo()),file.path(w,'provenance/R_session.txt'))
print(g);print(cv);print(evaluate(881))
