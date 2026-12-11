#!/usr/bin/env Rscript
# Step 05: S4–S15, reusing finalized Figure 2 and independent sensitivity models.
suppressPackageStartupMessages(library(ggplot2))
w<-normalizePath(commandArgs(TRUE)[1]);out<-file.path(w,'output','Supplementary');dir.create(out,showWarnings=FALSE)
filenames<-read.delim(file.path(w,'05_generate_plots/supplementary_filenames.tsv'))
figure_names<-setNames(filenames$basename,filenames$figure)
reg<-read.delim(file.path(w,'inputs/methods.tsv'));display<-read.delim(file.path(w,'inputs/display_order.tsv'))
labels<-setNames(display$label,display$method);tasks<-c('ADT','ATAC','CellType','Stimulation');tl<-c(ADT='ADT',ATAC='ATAC',CellType='Cell type',Stimulation='Stimulation')
cvmain<-read.delim(file.path(w,'05_generate_plots/plot_data/extended_curves.tsv'));cvmain<-subset(cvmain,group=='main')
ptmain<-read.delim(file.path(w,'04_fit_models/results/all_points.tsv'));ptmain<-subset(ptmain,group=='main')
ranks<-c('5'='#999999','10'='#28649A','20'='#38866B','30'='#CC7042','50'='#8965A8')
plot_grid<-function(cv,pts,methods,axis,number,sensitivity=FALSE) {
 targets<-if(axis=='batch')'ADT' else tasks
 levels<-unlist(lapply(methods,function(m)paste(labels[[m]],tl[targets],sep=' – ')),use.names=FALSE)
 facet<-function(z) {
  z<-z[z$method %in% methods & z$axis==axis,]
  z$subplot<-factor(paste(labels[z$method],tl[z$target],sep=' – '),levels=levels)
  z$color<-if(sensitivity)factor(z$scoring_rank,levels=c(5,10,20,30,50)) else factor('fit')
  z
 }
 cv<-facet(cv);pts<-facet(pts)
 stopifnot(nrow(cv)>0,nrow(pts)>0,all(is.finite(cv$I_fitted)),all(is.finite(pts$mean)))
 boundaries<-unique(cv[,c('subplot','observed_max')])
 p<-ggplot()
 if(axis!='batch')p<-p+geom_vline(data=boundaries,aes(xintercept=observed_max),color='#AAAAAA',linetype='dashed',linewidth=.25)
 p<-p+geom_errorbar(data=pts,aes(x=x,ymin=mean-sd,ymax=mean+sd,color=color),width=0,linewidth=.2,alpha=.4,show.legend=FALSE)+
  geom_line(data=subset(cv,x<=observed_max),aes(x,I_fitted,color=color),linewidth=.45)+
  geom_line(data=subset(cv,x>=observed_max & axis!='batch'),aes(x,I_fitted,color=color),linetype='dashed',linewidth=.45,show.legend=FALSE)+
  geom_point(data=pts,aes(x,mean,color=color),size=.6,show.legend=FALSE)+
  facet_wrap(~subplot,labeller=labeller(subplot=label_wrap_gen(width=26)),ncol=if(axis=='batch')5 else 4,scales='free_y',axes='all',axis.labels='all')+
  labs(x=switch(axis,umi='Median RNA UMI',cell='Number of cells',batch='Number of batches'),y=NULL)+
  theme_classic(base_size=8,base_family='sans')+
  theme(strip.background=element_blank(),strip.text=element_text(size=7.5,margin=margin(b=5)),axis.line=element_line(linewidth=.3),axis.ticks=element_line(linewidth=.3),axis.ticks.length=grid::unit(1,'mm'),axis.text=element_text(size=6.5,color='#333333'),axis.title=element_text(size=8),panel.spacing=grid::unit(12,'pt'),plot.margin=margin(5,20,5,5),legend.position=if(sensitivity)'bottom' else 'none',legend.text=element_text(size=7),legend.title=element_text(size=7),legend.key.height=grid::unit(7,'pt'),legend.key.width=grid::unit(14,'pt'))
 if(sensitivity)p<-p+scale_color_manual(values=ranks,name='Scoring dimension',drop=FALSE)
 else p<-p+scale_color_manual(values=c(fit='#28649A'))
 if(axis=='umi')p<-p+scale_x_continuous(limits=c(0,5000),breaks=c(0,2500,5000),labels=c('0','2,500','5,000'),expand=expansion(mult=c(0,0)))
 if(axis=='cell')p<-p+scale_x_log10(limits=c(100,100000),breaks=c(100,1000,16000,100000),labels=c('100','1k','16k','100k'),expand=expansion(mult=c(0,0)))
 if(axis=='batch')p<-p+scale_x_continuous(limits=c(0,103),breaks=c(0,25,50,75,100),expand=expansion(mult=c(0,0)))
 nr<-if(axis=='batch')ceiling(length(methods)/5) else length(methods)
 width<-if(axis=='batch')9 else 7.2;height<-nr*1.35+if(sensitivity).5 else .3
 for(ext in c('png','pdf'))ggsave(file.path(out,paste0(figure_names[[as.character(number)]],'.',ext)),p,width=width,height=height,dpi=300,bg='white',device=if(ext=='pdf')grDevices::cairo_pdf else 'png',limitsize=FALSE)
}
for(j in seq_along(unique(display$display_class))) {
 methods<-display$method[display$display_class==unique(display$display_class)[j]]
 plot_grid(cvmain,ptmain,methods,'umi',j+3)
 plot_grid(cvmain,ptmain,methods,'cell',j+7)
}
plot_grid(cvmain,ptmain,display$method,'batch',12)
if('--main-only' %in% commandArgs(TRUE))quit(status=0)
s<-file.path(w,'04_fit_models/supplementary/results');methods<-c('pca','scgpt','geneformer','scvi','autoencoder')
cv<-read.delim(file.path(s,'dogma_curves.tsv'));pt<-read.delim(file.path(s,'dogma_points.tsv'))
plot_grid(cv,pt,methods,'umi',13,TRUE);plot_grid(cv,pt,methods,'cell',14,TRUE)
if('--dogma-only' %in% commandArgs(TRUE))quit(status=0)
plot_grid(read.delim(file.path(s,'batch_curves.tsv')),read.delim(file.path(s,'batch_points.tsv')),methods,'batch',15,TRUE)
writeLines(capture.output(sessionInfo()),file.path(w,'05_generate_plots/supplementary_session.txt'))
