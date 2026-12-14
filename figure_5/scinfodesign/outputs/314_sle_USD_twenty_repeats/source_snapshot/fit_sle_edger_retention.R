#!/usr/bin/env Rscript
# New, explicitly specified edgeR analysis, not an assertion of exact author code.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==3)
out <- normalizePath(args[1]); mode <- args[2]; ct <- args[3]
stopifnot(mode %in% c("full","designs"))
.libPaths(c(file.path(out,"environment","R_library"),.libPaths()))
suppressPackageStartupMessages(library(edgeR))
stopifnot(packageVersion("edgeR")==package_version("4.0.16"))
features <- read.csv(file.path(out,"FEATURES.csv"),stringsAsFactors=FALSE)
donors <- read.csv(file.path(out,"COUNTS_DONOR_ORDER.csv"),stringsAsFactors=FALSE,colClasses=c(donor_id="character"))
runs <- read.csv(file.path(out,"RUN_MANIFEST.csv"),stringsAsFactors=FALSE)
samples <- read.csv(file.path(out,"SAMPLE_AVAILABILITY.csv"),stringsAsFactors=FALSE,colClasses=c(donor_id="character"))
runs <- runs[if(mode=="full") runs$run_id=="full" else runs$run_id!="full",,drop=FALSE]
anc_names <- c("Asian","European American")
anc_tags <- c("Asian","European")

read_counts <- function(run) {
 con <- gzfile(file.path(out,"counts",paste0(run,"__",ct,".int32.gz")),"rb")
 on.exit(close(con))
 x <- readBin(con,"integer",n=nrow(features)*nrow(donors),size=4,endian="little",signed=TRUE)
 stopifnot(length(x)==nrow(features)*nrow(donors), all(x>=0))
 matrix(x,nrow=nrow(features),ncol=nrow(donors),dimnames=list(features$feature_id,donors$donor_id))
}

independent_nuisance <- function(x) {
 keep <- integer(0)
 for(j in seq_len(ncol(x))) {
  trial <- x[,c(keep,j),drop=FALSE]
  if(qr(trial,tol=1e-9)$rank>length(keep)) keep <- c(keep,j)
 }
 x[,keep,drop=FALSE]
}

fit_one <- function(counts,run_id,anc,tag) {
 output <- file.path(out,"statistics",paste0(run_id,"__",ct,"__",tag,".csv.gz"))
 if(file.exists(output)) stop("Refusing to overwrite completed fit: ",output)
 library_total <- colSums(counts)
 m <- samples[samples$run_id==run_id & samples$cell_type==ct,,drop=FALSE]
 m <- m[match(donors$donor_id,m$donor_id),,drop=FALSE]
 stopifnot(identical(m$donor_id,donors$donor_id),all(library_total==m$all_gene_library))
 ancestry_scope <- donors$ancestry==anc
 age_mean <- mean(donors$age[ancestry_scope]); age_sd <- sd(donors$age[ancestry_scope])
 use <- ancestry_scope & library_total>0
 meta <- donors[use,,drop=FALSE]
 disease <- as.integer(meta$disease=="systemic lupus erythematosus")
 nuisance <- cbind(intercept=1,age=(meta$age-age_mean)/age_sd,
                   cohort_fraction_1=meta$cohort_fraction_1,
                   cohort_fraction_2=meta$cohort_fraction_2,
                   cohort_fraction_3=meta$cohort_fraction_3)
 nuisance <- independent_nuisance(nuisance)
 design <- cbind(nuisance,disease=disease)
 reason <- "estimable"
 if(sum(disease==0)<3 || sum(disease==1)<3) reason <- "insufficient_donor_groups"
 if(qr(design,tol=1e-9)$rank<ncol(design)) reason <- "disease_not_identifiable"
 if(nrow(design)-ncol(design)<3) reason <- "insufficient_residual_df"
 family_path <- file.path(out,"statistics",paste0("family__",ct,"__",tag,".csv"))
 if(mode=="full") {
  if(reason!="estimable") stop("Full stratum not estimable: ",ct," ",anc," ",reason)
  d0 <- DGEList(counts=counts[,use,drop=FALSE],lib.size=library_total[use])
  keep <- filterByExpr(d0,group=disease,min.count=10,min.total.count=15,large.n=10,min.prop=0.7)
  if(sum(keep)<50) stop("Too few Full-tested genes: ",ct," ",anc)
  write.csv(data.frame(raw_index=features$raw_index,feature_id=features$feature_id,full_tested=keep),family_path,row.names=FALSE)
 } else {
  fam <- read.csv(family_path,stringsAsFactors=FALSE)
  stopifnot(identical(fam$feature_id,features$feature_id))
  keep <- fam$full_tested
 }
 ids <- which(keep)
 result <- data.frame(raw_index=features$raw_index[ids],feature_id=features$feature_id[ids],
        logFC=NA_real_,logCPM=NA_real_,F=NA_real_,PValue=1,FDR=1,
        status=reason,stringsAsFactors=FALSE)
 testable <- rowSums(counts[ids,use,drop=FALSE])>0
 result$status[!testable] <- "all_zero_in_design"
 normalization <- rep(NA_real_,sum(use))
 if(reason=="estimable") {
  if(sum(testable)<50) stop("Too few nonzero genes for fitting: ",run_id," ",ct," ",anc)
  d <- DGEList(counts=counts[ids[testable],use,drop=FALSE],lib.size=library_total[use])
  d <- calcNormFactors(d,method="TMM",logratioTrim=0.3,sumTrim=0.05,doWeighting=TRUE,Acutoff=-1e10)
  normalization <- d$samples$norm.factors
  d <- estimateDisp(d,design=design,robust=TRUE,trend.method="locfit",min.row.sum=5,
                    grid.length=21,grid.range=c(-10,10),tol=1e-6,winsor.tail.p=c(0.05,0.1))
  fit <- glmQLFit(d,design=design,robust=TRUE,abundance.trend=TRUE,legacy=TRUE,
                  prior.count=0.125,winsor.tail.p=c(0.05,0.1))
  test <- glmQLFTest(fit,coef=which(colnames(design)=="disease"),poisson.bound=TRUE)
  stopifnot(identical(rownames(test$table),features$feature_id[ids[testable]]))
  for(field in c("logFC","logCPM","F","PValue")) result[testable,field] <- test$table[[field]]
  stopifnot(all(is.finite(result$PValue)),all(result$PValue>=0 & result$PValue<=1))
  result$FDR <- p.adjust(result$PValue,method="BH",n=length(ids))
 }
 result$is_DE <- result$status=="estimable" & result$FDR<0.05 & abs(result$logFC)>0.5
 result$is_DE[is.na(result$is_DE)] <- FALSE
 result$cell_type <- ct; result$ancestry <- tag; result$run_id <- run_id
 con <- gzfile(output,"wt"); write.csv(result,con,row.names=FALSE,na="NA"); close(con)
 support <- data.frame(donor_id=donors$donor_id,disease=donors$disease,ancestry=donors$ancestry,
             in_ancestry_scope=ancestry_scope,used=use,n_cells=m$n_cells,all_gene_library=library_total,TMM_factor=NA_real_)
 support$TMM_factor[use] <- normalization
 write.csv(support,file.path(out,"statistics",paste0("donors__",run_id,"__",ct,"__",tag,".csv")),row.names=FALSE)
 write.csv(data.frame(donor_id=meta$donor_id,design),file.path(out,"statistics",paste0("model__",run_id,"__",ct,"__",tag,".csv")),row.names=FALSE)
 audit <- data.frame(run_id=run_id,cell_type=ct,ancestry=tag,status=reason,n_control=sum(disease==0),n_SLE=sum(disease==1),
         n_genes_family=length(ids),n_genes_nonzero=sum(testable),n_DE=sum(result$is_DE),
         design_columns=paste(colnames(design),collapse=";"),residual_df=nrow(design)-ncol(design),
         zero_library_donors=sum(ancestry_scope & library_total==0),TMM_min=min(normalization),TMM_max=max(normalization))
 write.csv(audit,file.path(out,"statistics",paste0("audit__",run_id,"__",ct,"__",tag,".csv")),row.names=FALSE)
 cat(format(Sys.time(),tz="UTC"),run_id,ct,tag,"family",length(ids),"DE",sum(result$is_DE),"\n");flush.console()
}
for(i in seq_len(nrow(runs))) {
 x <- read_counts(runs$run_id[i])
 for(j in seq_along(anc_names)) fit_one(x,runs$run_id[i],anc_names[j],anc_tags[j])
}
cat("PASS",mode,ct,"\n")
