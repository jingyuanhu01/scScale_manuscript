# Run from the figure directory. Always keep the reference tables intact.
base <- normalizePath(".")
dest <- file.path(base,"refit")
dir.create(dest,showWarnings=FALSE)
file.copy(list.files("data",pattern="csv$",full.names=TRUE),dest,overwrite=TRUE)
setwd(dest)
source("../scripts/r/utils.R")
source("../scripts/r/effective-scaling-fit.R")
source("../scripts/r/empirical-fit.R")
source("../scripts/r/cell.R",local=TRUE)
source("../scripts/r/umi.R",local=TRUE)
source("../scripts/r/text.R",local=TRUE)
source("../scripts/r/accuracy.R",local=TRUE)
params <- read.csv("scScale_parameters.csv")
stopifnot(nrow(params)==15)
n95 <- with(params,B/expm1(0.05*I_infinity/C))
fg <- read.csv("panelFG.csv")
key <- paste(c('Mistral'='mistral','Qwen'='qwen','GPT-OSS'='gpt-oss','Llama'='llama2','Phi'='phi')[fg$generator],tolower(fg$encoder),sep='-')
idx <- match(key,params$pair)
stopifnot(!anyNA(idx))
fg$I_infinity_nats <- params$I_infinity[idx]
fg$n95_cells <- n95[idx]
fg$n95_first_integer <- ceiling(fg$n95_cells)
fg$target_nats <- .95*fg$I_infinity_nats
fg$C <- params$C[idx]; fg$B <- params$B[idx]; fg$R2 <- params$r_squared[idx]
write.csv(fg,'panelFG.csv',row.names=FALSE)
