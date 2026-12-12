root <- '/n/holylabs/rongma_lab/Lab/scaling_law'
.libPaths(c(file.path(root,'.rlib'), .libPaths()))
suppressPackageStartupMessages(library(scScale))
stopifnot(as.character(packageVersion('scScale')) == '0.0.5')
parent <- file.path(root,'jingyuan/tcell_conservative_mp_edge_20261105')
w <- file.path(parent,'clean_400')
model <- readRDS(file.path(parent,'model/smoothed_mp_edge.rds'))
d <- read.csv(file.path(w,'tables/matrix_manifest.csv'))
s <- read.csv(gzfile(file.path(w,'tables/spectra_400.csv.gz')))
quant <- getFromNamespace('scscale_mp_quantile_grid','scScale')
dens <- getFromNamespace('scscale_mp_density','scScale')
summary <- list(); spectra <- list(); qq <- list(); density <- list()
for (i in seq_len(nrow(d))) {
    r <- d[i,]; e <- s$eigenvalue[s$matrix_id == r$matrix_id]
    cX <- r$p_positive/r$n
    edge <- exp(predict(model,log(r$U))$y)
    tau <- edge/(1+sqrt(cX))^2
    lower <- tau*(1-sqrt(cX))^2
    cutoff <- edge*1.02
    bulk <- sort(e[e <= edge]); pp <- ppoints(length(bulk))
    q <- quant(c_X=cX,prob=pp,tau2=tau,grid_n=30000)
    xx <- seq(lower,edge,length.out=3000)
    central <- pp>=.1 & pp<=.9
    summary[[i]] <- data.frame(r, c_X=cX, smooth_mp_edge=edge, conservative_cutoff=cutoff,
        smooth_tau2=tau, mp_lower=lower, n_bulk=length(bulk), n_above_edge=sum(e>edge),
        n_conservative=sum(e>cutoff), n_borderline=sum(e>edge & e<=cutoff),
        qq_rmse_log=sqrt(mean(log(bulk/q)^2)),
        central_qq_rmse_log=sqrt(mean(log(bulk[central]/q[central])^2)),
        below_mp_lower=sum(bulk<lower))
    spectra[[i]] <- data.frame(matrix_id=r$matrix_id,rank=seq_along(e),eigenvalue=e,
        classification=ifelse(e>cutoff,'conservative_spike',ifelse(e>edge,'borderline','bulk')))
    qq[[i]] <- data.frame(matrix_id=r$matrix_id,probability=pp,mp_quantile=q,empirical_quantile=bulk)
    density[[i]] <- data.frame(matrix_id=r$matrix_id,eigenvalue=xx,
        density=dens(xx,c_X=cX,tau2=tau)/min(1,1/cX))
}
write.csv(do.call(rbind,summary),file.path(w,'tables/fit_diagnostics.csv'),row.names=FALSE)
write.csv(do.call(rbind,spectra),gzfile(file.path(w,'tables/spectrum_calls.csv.gz')),row.names=FALSE)
write.csv(do.call(rbind,qq),gzfile(file.path(w,'tables/qq.csv.gz')),row.names=FALSE)
write.csv(do.call(rbind,density),gzfile(file.path(w,'tables/mp_density.csv.gz')),row.names=FALSE)
write.csv(data.frame(U=400,smooth_mp_edge=exp(predict(model,log(400))$y)),file.path(w,'tables/edge_at_400.csv'),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(w,'provenance/R_session.txt'))
print(do.call(rbind,summary))
