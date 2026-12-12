root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
w <- file.path(root,'jingyuan/tcell_gap_cutoff_20261105')
p <- file.path(root,'jingyuan/tcell_conservative_mp_edge_20261105')
d <- read.csv(file.path(w,'tables/matrix_cutoffs.csv'))
cv <- read.csv(file.path(w,'tables/smoothing_cv.csv'),colClasses=c(rule='character'))
df <- cv$df[cv$rule=='99' & cv$selected]
mp_model <- readRDS(file.path(p,'model/smoothed_mp_edge.rds'))
curves <- list()
for(i in 1:5) {
  z <- d[d$matrix_id=='original_full' | d$replicate!=i,]
  g <- do.call(rbind,lapply(split(z,z$target_umi),function(a)
    data.frame(U=mean(a$U),y=median(log(a$raw_excess_99)))))
  g <- g[order(g$U),]
  fit <- smooth.spline(log(g$U),g$y,df=df,all.knots=TRUE)
  evaluate <- function(u) exp(predict(mp_model,log(u))$y)+exp(predict(fit,log(u))$y)
  d[[paste0('smooth_cutoff_loo',i)]]<-evaluate(d$U)
  u<-exp(seq(log(45),log(881),length.out=600))
  curves[[i]]<-data.frame(omitted_replicate=i,U=u,cutoff=evaluate(u))
}
write.csv(d,file.path(w,'tables/matrix_cutoffs.csv'),row.names=FALSE)
write.csv(do.call(rbind,curves),file.path(w,'tables/leaveout_curves.csv'),row.names=FALSE)
