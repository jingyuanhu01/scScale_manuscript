root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
w <- file.path(root,'jingyuan/tcell_gap_cutoff_20261105')
p <- file.path(root,'jingyuan/tcell_conservative_mp_edge_20261105')
d <- read.csv(file.path(w,'tables/raw_gap_cutoffs.csv'))
mp_model <- readRDS(file.path(p,'model/smoothed_mp_edge.rds'))
mp_edge <- function(u) exp(predict(mp_model,log(u))$y)
dfs <- seq(3,8,by=.5)
curves <- list(); summaries <- list(); cvs <- list()
for(suffix in c('99','975','95','99a','99b')) {
  response <- paste0('raw_excess_',suffix)
  g <- do.call(rbind,lapply(split(d,d$target_umi),function(z)
    data.frame(target_umi=z$target_umi[1],U=mean(z$U),n=nrow(z),
      log_excess_median=median(log(z[[response]])),raw_cutoff_median=median(z[[paste0('raw_cutoff_',suffix)]]))))
  g <- g[order(g$U),]; rownames(g)<-NULL
  stopifnot(nrow(g)==28,all(is.finite(g$log_excess_median)))
  x<-log(g$U); y<-g$log_excess_median
  loss <- sapply(dfs,function(df)vapply(seq_along(x),function(i){
    f<-smooth.spline(x[-i],y[-i],df=df,all.knots=TRUE)
    (y[i]-predict(f,x[i])$y)^2
  },numeric(1)))
  cv <- data.frame(rule=suffix,df=dfs,mse=colMeans(loss),se=apply(loss,2,sd)/sqrt(length(x)))
  best<-which.min(cv$mse); selected<-which(cv$mse<=cv$mse[best]+cv$se[best])[1]
  fit<-smooth.spline(x,y,df=dfs[selected],all.knots=TRUE)
  cv$selected<-seq_len(nrow(cv))==selected; cv$minimum_cv<-seq_len(nrow(cv))==best
  cutoff <- function(u) mp_edge(u)+exp(predict(fit,log(u))$y)
  d[[paste0('smooth_cutoff_',suffix)]]<-cutoff(d$U)
  g$smooth_cutoff<-cutoff(g$U); g$mp_edge<-mp_edge(g$U); g$rule<-suffix
  u<-exp(seq(log(45),log(881),length.out=600))
  curves[[suffix]]<-data.frame(rule=suffix,U=u,mp_edge=mp_edge(u),cutoff=cutoff(u))
  summaries[[suffix]]<-g; cvs[[suffix]]<-cv
  saveRDS(fit,file.path(w,'model',paste0('log_gap_excess_',suffix,'.rds')))
}
write.csv(d,file.path(w,'tables/matrix_cutoffs.csv'),row.names=FALSE)
write.csv(do.call(rbind,curves),file.path(w,'tables/cutoff_curves.csv'),row.names=FALSE)
write.csv(do.call(rbind,summaries),file.path(w,'tables/depth_cutoffs.csv'),row.names=FALSE)
write.csv(do.call(rbind,cvs),file.path(w,'tables/smoothing_cv.csv'),row.names=FALSE)
stopifnot(all(d$smooth_cutoff_99>d$mp_edge))
writeLines(capture.output(sessionInfo()),file.path(w,'provenance/R_session.txt'))
print(do.call(rbind,cvs)[do.call(rbind,cvs)$selected,])
print(d[d$matrix_id %in% c('original_full','u0400_r1'),c('matrix_id','U','mp_edge','raw_k_99','raw_cutoff_99','smooth_cutoff_99')])
