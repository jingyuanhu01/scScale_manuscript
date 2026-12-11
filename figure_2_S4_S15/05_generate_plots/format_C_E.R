# Submission C/E: original 7.2 x 1.65-inch manuscript format, current independent fits.
suppressPackageStartupMessages(library(ggplot2))
w<-normalizePath(commandArgs(TRUE)[1]);out<-file.path(w,'output','Figure2')
allcurves<-read.delim(file.path(w,'05_generate_plots/plot_data/extended_curves.tsv'))
cfg<-list(methods=c('pca','umap','scvi','scgpt','geneformer'),labels=c('PCA','UMAP','scVI','scGPT','Geneformer'),colors=c(pca='#28649A',umap='#CC7042',scvi='#38866B',scgpt='#8965A8',geneformer='#B38A14'))
targets<-c('ADT','ATAC','CellType','Stimulation')
facet_labels <- c(ADT='italic(I)*(plain(RNA)*","~plain(ADT))', ATAC='italic(I)*(plain(RNA)*","~plain(ATAC))',CellType='italic(I)*(plain(RNA)*","~"Cell type")',Stimulation='italic(I)*(plain(RNA)*","~"Stimulation")')
for(axis in c('umi','cell')) {
 cv<-allcurves[allcurves$group=='main' & allcurves$axis==axis & allcurves$method %in% cfg$methods,]
 observations<-lapply(cfg$methods,function(m){
  z<-readRDS(file.path(w,'inputs/dogma',paste0(m,'_',axis,'.rds')))
  data.frame(method=m,target=z$target,x=z[[if(axis=='umi')'U' else 'n']],y=z$I_empirical)
 })
 obs<-do.call(rbind,observations);cv$y<-cv$I_fitted
 obs$method<-factor(obs$method,levels=cfg$methods);cv$method<-factor(cv$method,levels=cfg$methods)
 obs$target<-factor(obs$target,levels=targets);cv$target<-factor(cv$target,levels=targets)
 boundaries<-unique(cv[,c('target','observed_max')])
 stopifnot(all(is.finite(cv$y)),all(is.finite(obs$y)),length(unique(cv$method))==5)
 p<-ggplot()+
  geom_vline(data=boundaries,aes(xintercept=observed_max),color='#AAAAAA',linewidth=.3,linetype='dashed')+
  geom_line(data=subset(cv,x<=observed_max),aes(x,y,color=method),linewidth=.48)+
  geom_line(data=subset(cv,x>=observed_max),aes(x,y,color=method),linewidth=.48,linetype='dashed',show.legend=FALSE)+
  geom_point(data=obs,aes(x,y,color=method),size=.55,alpha=.6,show.legend=FALSE)+
  scale_color_manual(values=cfg$colors,breaks=cfg$methods,labels=cfg$labels,name=NULL)+
  facet_wrap(~target,nrow=1,scales='free_y',labeller=as_labeller(facet_labels,label_parsed))+
  labs(x=if(axis=='umi')'Median RNA UMI' else 'Number of cells',y=NULL)+
  guides(color=guide_legend(nrow=1))+
  theme_classic(base_size=8,base_family='sans') +
  theme(strip.background=element_blank(),strip.text=element_text(size=8,margin=margin(b=5)),axis.line=element_line(linewidth=0.3),axis.ticks=element_line(linewidth=0.3),axis.ticks.length=grid::unit(1,'mm'),axis.text=element_text(color='#333333',size=7),axis.title=element_text(size=8,margin=margin(t=2)),plot.margin=margin(3,14,2,2),panel.spacing.x=grid::unit(15,'pt'),legend.position='bottom',legend.text=element_text(size=7),legend.key.height=grid::unit(7,'pt'),legend.key.width=grid::unit(14,'pt'),legend.margin=margin(0,0,0,0),legend.box.spacing=grid::unit(2,'pt'))
 p<-p+scale_y_continuous(limits=c(0,NA),breaks=scales::breaks_pretty(n=3),expand=expansion(mult=c(0,.08)))
 if(axis=='umi')p<-p+scale_x_continuous(limits=c(0,5000),breaks=c(0,2500,5000),labels=c('0','2,500','5,000'),expand=expansion(mult=c(0,0)))
 else p<-p+scale_x_log10(limits=c(100,100000),breaks=c(100,1000,4000,16000,100000),labels=c('100','1k','4k','16k','100k'),expand=expansion(mult=c(0,0)))
 stem<-if(axis=='umi')'Figure2_C_UMI' else 'Figure2_E_cell_number'
 for(ext in c('png','pdf'))ggsave(file.path(out,paste0(stem,'.',ext)),p,width=7.2,height=1.65,units='in',dpi=300,bg='white',device=if(ext=='pdf')grDevices::cairo_pdf else 'png')
}
