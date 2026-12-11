#!/usr/bin/env Rscript
# 01 — Install the pinned fit package and plotting dependencies; no data download needed.
self<-sub('^--file=','',grep('^--file=',commandArgs(FALSE),value=TRUE)[1])
w<-normalizePath(file.path(dirname(self),'..'))
options(repos=c(CRAN='https://cloud.r-project.org'))
if(!requireNamespace('remotes',quietly=TRUE))install.packages('remotes')
if(!requireNamespace('ggplot2',quietly=TRUE))install.packages('ggplot2')
if(packageVersion('ggplot2')<'3.5.0')install.packages('ggplot2')
ref<-trimws(readLines(file.path(w,'scscale-version.txt'),warn=FALSE)[1])
stopifnot(grepl('^[0-9a-f]{40}$',ref))
remotes::install_github(paste0('ChesleaZ/scScale@',ref),upgrade='never',build_vignettes=FALSE,force=TRUE)
stopifnot(as.character(packageVersion('scScale'))=='0.2.1')
