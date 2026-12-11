# Original 2 x 1.5-inch F/G format, using current scScale fits and score summaries.
suppressPackageStartupMessages(library(ggplot2))
w<-normalizePath(commandArgs(TRUE)[1]);out<-file.path(w,'output','Figure2')
allcurves<-read.delim(file.path(w,'05_generate_plots/plot_data/extended_curves.tsv'))
points<-read.delim(file.path(w,'04_fit_models/results/all_points.tsv'))
bs<-c(1,4,8,16)
means<-subset(points,group=='stratified');means$n_participants<-as.integer(sub('B=','',means$target));means<-means[means$n_participants %in% bs,]
means$n_cells<-means$x;means$I_empirical<-means$mean;means$sd_I<-means$sd;means$B<-factor(means$n_participants,levels=bs)
curves<-subset(allcurves,group=='stratified' & x>=500);curves$n_participants<-as.integer(sub('B=','',curves$target));curves<-curves[curves$n_participants %in% bs,];curves$n_cells<-curves$x;curves$B<-factor(curves$n_participants,levels=bs)
stopifnot(nrow(means)==20,all(means$replicates==20),min(curves$x)==500)
colors<-c('1'='#A9CBE3','4'='#699FC7','8'='#28649A','16'='#123E66')
means$plot_n_cells<-10^(log10(means$n_cells)+(as.integer(means$B)-2.5)*0.022)
plot<-ggplot()+
 geom_errorbar(data=means,aes(plot_n_cells,ymin=I_empirical-sd_I,ymax=I_empirical+sd_I,color=B),width=0.014,linewidth=0.35,alpha=0.7,show.legend=FALSE)+
 geom_line(data=curves,aes(n_cells,I_fitted,color=B),linewidth=0.55)+
 geom_point(data=means,aes(plot_n_cells,I_empirical,color=B),size=1,shape=16,show.legend=FALSE)+
 scale_x_log10(breaks=c(500,1000,2000,4000,8000),labels=c('500','1k','2k','4k','8k'),expand=expansion(mult=c(0.015,0.02)))+
 scale_y_continuous(breaks=scales::breaks_pretty(n=3),expand=expansion(mult=c(0.08,0.1)))+
 scale_color_manual(values=colors,name='Batches',guide=guide_legend(nrow=1))+
 labs(title=expression(italic(I)*'('*plain(RNA)*', '*plain(ADT)*')'),x='Number of cells',y=NULL)+
 theme_classic(base_size=8)+
 theme(plot.title=element_text(size=8,hjust=0.5,margin=margin(b=3)),axis.line=element_line(linewidth=0.3),axis.ticks=element_line(linewidth=0.3),axis.ticks.length=grid::unit(1,'mm'),axis.text=element_text(size=7,color='#333333'),axis.title=element_text(size=8,margin=margin(t=2)),legend.position='bottom',legend.text=element_text(size=6),legend.title=element_text(size=6),legend.key.width=grid::unit(7,'pt'),legend.key.height=grid::unit(6,'pt'),legend.spacing.x=grid::unit(1,'pt'),legend.margin=margin(0,0,0,0),legend.box.spacing=grid::unit(1,'pt'),plot.margin=margin(3,7,2,2))
for(ext in c('png','pdf'))ggsave(file.path(out,paste0('Figure2_F_fixed_batch_cell_number.',ext)),plot,device=if(ext=='pdf')grDevices::cairo_pdf else 'png',width=2,height=1.5,units='in',dpi=300,bg='white')

cfg<-list(methods=c('pca','scvi','scgpt','geneformer'),labels=c('PCA','scVI','scGPT','Geneformer'),colors=c(pca='#28649A',scvi='#38866B',scgpt='#8965A8',geneformer='#B38A14'))
cv<-subset(allcurves,group=='main' & axis=='batch' & method %in% cfg$methods);cv$n_participants<-cv$x
cv$method<-factor(cv$method,levels=cfg$methods)
g<-subset(points,group=='main' & axis=='batch' & method %in% cfg$methods);g$n_participants<-g$x;g$mean_I_empirical<-g$mean;g$sd_I_empirical<-g$sd
g$plot_B<-g$n_participants+(match(g$method,cfg$methods)-2.5)*.65;g$method<-factor(g$method,levels=cfg$methods)
stopifnot(nrow(g)==44,all(g$replicates==10),all(is.finite(cv$I_fitted)))
plot<-ggplot()+
 geom_errorbar(data=g,aes(plot_B,ymin=mean_I_empirical-sd_I_empirical,ymax=mean_I_empirical+sd_I_empirical,color=method),width=0.8,linewidth=0.25,alpha=0.45,show.legend=FALSE)+
 geom_line(data=cv,aes(n_participants,I_fitted,color=method),linewidth=0.5)+
 geom_point(data=g,aes(plot_B,mean_I_empirical,color=method),size=0.65,show.legend=FALSE)+
 scale_color_manual(values=cfg$colors,breaks=cfg$methods,labels=cfg$labels,name=NULL)+
 scale_x_continuous(breaks=c(0,50,100),expand=expansion(mult=c(0,0)))+
 scale_y_continuous(breaks=scales::breaks_pretty(n=4),expand=expansion(mult=c(0.06,0.08)))+
 coord_cartesian(xlim=c(0,103),clip='off')+
 labs(title=expression(italic(I)*'('*plain(RNA)*', '*plain(ADT)*')'),x='Number of batches',y=NULL)+
 guides(color=guide_legend(nrow=1,byrow=TRUE))+
 theme_classic(base_size=8)+
 theme(plot.title=element_text(size=8,hjust=0.5,margin=margin(b=3)),axis.line=element_line(linewidth=0.3),axis.ticks=element_line(linewidth=0.3),axis.ticks.length=grid::unit(1,'mm'),axis.text=element_text(color='#333333',size=7),axis.title=element_text(size=8,margin=margin(t=2)),plot.margin=margin(3,10,2,2),legend.position='bottom',legend.background=element_blank(),legend.key=element_blank(),legend.text=element_text(size=5.5),legend.key.height=grid::unit(6,'pt'),legend.spacing.x=grid::unit(1,'pt'),legend.key.width=grid::unit(6,'pt'),legend.margin=margin(0,0,0,0),legend.box.spacing=grid::unit(1,'pt'))
for(ext in c('png','pdf'))ggsave(file.path(out,paste0('Figure2_G_batch_number.',ext)),plot,device=if(ext=='pdf')grDevices::cairo_pdf else 'png',width=2,height=1.5,units='in',dpi=300,bg='white')
