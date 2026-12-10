#!/usr/bin/env python3
"""Refit with scScale, then draw S1 panels A–D. No cached fits are reused."""
from pathlib import Path
import argparse, subprocess, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, default=HERE/'intermediate')
parser.add_argument('--output', type=Path, default=HERE/'output')
args = parser.parse_args()
A=args.input.resolve(); F=args.output.resolve(); F.mkdir(parents=True,exist_ok=True)
# 1. All model fitting and MP density/quantile calculations use scScale.
R_CODE = r'''
suppressPackageStartupMessages(library(scScale))
args<-commandArgs(TRUE); a<-args[1]; w<-args[2]
dir.create(file.path(w,'fits'),showWarnings=FALSE)
meta<-list(n=4000,p=2000);depth<-read.csv(file.path(a,'depths.csv'));all<-list()
for(rate in c(.1,.35,1)){
 id<-sprintf('f%.2f',rate);s<-read.csv(file.path(a,paste0('spectrum_',id,'.csv')))
 path<-file.path(w,'fits',paste0(id,'.rds'))
 {
 fit<-scscale_fit(s$eigenvalue,input='eigenvalues',n=meta$n,p=meta$p,fit_umi=FALSE,mp_max_iter=300,mp_grid_n=20000)
 saveRDS(fit,path)}
 b<-fit$bulk;lambda<-fit$spectrum$eigenvalue;inbulk<-seq_along(lambda)%in%b$bulk_index;spike<-seq_along(lambda)%in%b$spike_index
 write.csv(data.frame(rank=seq_along(lambda),eigenvalue=lambda,bulk=inbulk,spike=spike),file.path(w,paste0(id,'_fit_spectrum.csv')),row.names=FALSE)
 x<-seq(b$mp_lower,b$lambda_plus,length.out=4000);d<-getFromNamespace('scscale_mp_density','scScale')(x,c_X=fit$c_X,tau2=b$tau2)
 write.csv(data.frame(eigenvalue=x,density=d/min(1,1/fit$c_X)),file.path(w,paste0(id,'_density.csv')),row.names=FALSE)
 e<-sort(lambda[b$bulk_index]);q<-getFromNamespace('scscale_mp_quantile_grid','scScale')(c_X=fit$c_X,prob=ppoints(length(e)),tau2=b$tau2,grid_n=20000)
 write.csv(data.frame(theoretical=q,empirical=e),file.path(w,paste0(id,'_qq.csv')),row.names=FALSE)
 h<-b$history[b$history$iteration==b$selected_iteration,,drop=FALSE]
 all[[id]]<-data.frame(id=id,fraction=rate,U=depth$U[depth$fraction==rate & depth$replicate==1],n=fit$n,p=fit$p,c=fit$c_X,tau2=b$tau2,lower=b$mp_lower,upper=b$lambda_plus,K=length(b$spike_index),qq_rmse_log=h$qq_rmse_log,ks=h$ks,support_fraction=h$support_fraction,stop_reason=b$stop_reason,version=as.character(packageVersion('scScale')))
 print(all[[id]])
}
write.csv(do.call(rbind,all),file.path(w,'fit_summary.csv'),row.names=FALSE)

cal<-read.csv(file.path(a,"calibration.csv"))
write.csv(scscale_spike_calibrate(cal),file.path(w,"calibration_fits.csv"),row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(w,"R-session.txt"))
'''
with tempfile.TemporaryDirectory() as tmp:
    script=Path(tmp)/'fit.R'; script.write_text(R_CODE)
    subprocess.run(['Rscript',str(script),str(A),str(F)],check=True)
# 2. Draw the spectral histograms and QQ panels.
fit=pd.read_csv(F/'fit_summary.csv');cal=pd.read_csv(A/'calibration.csv')
coeff=pd.read_csv(F/'calibration_fits.csv').query('component <= 6')
BLUE='#28789B';GRAY='#BBCAD1';ORANGE='#CB7733';INK='#33393D'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig=plt.figure(figsize=(10,14))
grid=fig.add_gridspec(4,2,width_ratios=[2.1,1],height_ratios=[1,1,1,1.2],hspace=.52,wspace=.3)
for row,r in enumerate(fit.itertuples()):
 id=r.id;s=pd.read_csv(F/f'{id}_fit_spectrum.csv');mp=pd.read_csv(F/f'{id}_density.csv');qq=pd.read_csv(F/f'{id}_qq.csv');title=f'{r.U:,.0f} UMIs/cell'
 bulk=s.loc[s.bulk,'eigenvalue'].to_numpy()
 # Full empirical spectrum; expand the bulk and retain every remote outlier.
 edge=r.upper;split=1.12*edge;v=s.eigenvalue.to_numpy();N=len(v)
 maxv=float(v.max());rightmin=split;rightmax=maxv*1.15
 gs=grid[row,0].subgridspec(1,2,width_ratios=[3.25,1.45],wspace=.06)
 ax=fig.add_subplot(gs[0]);right=fig.add_subplot(gs[1],sharey=ax)
 ax.axvspan(0,edge,color='#EAF3F7',zorder=0);ax.axvspan(edge,split,color='#FCF0E7',zorder=0)
 right.set_facecolor('#FCF0E7')
 bins=np.unique(np.r_[np.linspace(0,edge,61),np.linspace(edge,split,8)]);h,e=np.histogram(v,bins=bins);heights=h/(N*np.diff(e))
 ax.bar(e[:-1],heights,width=np.diff(e),align='edge',color=np.where((e[:-1]+e[1:])/2>edge,ORANGE,GRAY),edgecolor='white',linewidth=.2,zorder=2)
 weight=float(s.bulk.sum())/N
 ax.plot(mp.eigenvalue,mp.density*weight,color=BLUE,lw=1.6,zorder=3)
 ax.axvline(edge,color=INK,ls='--',lw=.8)
 rbins=np.geomspace(rightmin,rightmax,30);h,e=np.histogram(v,bins=rbins)
 right.bar(e[:-1],h/(N*np.diff(e)),width=np.diff(e),align='edge',color=ORANGE,edgecolor='none')
 ax.set(xlim=(0,split),xlabel='Eigenvalue',ylabel='Density');right.set(xscale='log',xlim=(rightmin,rightmax),xlabel='Eigenvalue (log)')
 ymax=max(heights.max(),(mp.density*weight).max())*1.13;ax.set_ylim(0,ymax)
 for target,vals in [(ax,v[(v>edge)&(v<=split)]),(right,v[v>=rightmin])]:
  target.vlines(vals,0,.045,transform=target.get_xaxis_transform(),color=ORANGE,lw=.8,zorder=5)
 ax.text(edge*.5,ymax*.94,'Noise',ha='center',va='top',fontsize=8,color=BLUE)
 right.text(.5,.94,'Signal',transform=right.transAxes,ha='center',va='top',fontsize=8,color=ORANGE)
 right.tick_params(axis='y',left=False,labelleft=False);right.spines['left'].set_visible(False)
 ax.spines['right'].set_visible(False)
 # Axis-break marks; right range is logarithmic and all eigenvalues are retained.
 kwargs=dict(color=INK,clip_on=False,lw=.7)
 ax.plot((.988,1.012),(-.018,.018),transform=ax.transAxes,**kwargs)
 right.plot((-.026,.026),(-.018,.018),transform=right.transAxes,**kwargs)
 ticks=[t for t in [1,3,10,30,100,300,1000] if rightmin<=t<=rightmax]
 right.xaxis.set_major_locator(FixedLocator(ticks))
 right.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'))
 right.xaxis.set_minor_formatter(NullFormatter())
 ax.set_title(title, pad=15)
 ax=fig.add_subplot(grid[row,1]);lo=min(qq.theoretical.min(),qq.empirical.min());hi=max(qq.theoretical.max(),qq.empirical.max());pad=(hi-lo)*.025
 ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],color=INK,ls='--',lw=.8);ax.scatter(qq.theoretical,qq.empirical,s=7,color=BLUE,linewidths=0,alpha=.65)
 ax.set(xlabel='MP quantile',ylabel='Bulk quantile',title=title,xlim=(lo-pad,hi+pad),ylim=(lo-pad,hi+pad));ax.set_aspect('equal')

# 3. Draw the six calibrated spike trajectories and their R-squared values.
colors=[BLUE,ORANGE,'#2D8B75','#8971AD','#B49A28','#BD6080']
markers=['o','s','^','D','v','P']
ax=fig.add_subplot(grid[3,0]); bars=fig.add_subplot(grid[3,1])
means=cal.groupby(['component','fraction'],as_index=False)[['U','q_X']].mean()
for c,color,marker in zip(coeff.itertuples(),colors,markers):
    g=means[means.component.eq(c.component)].sort_values('U')
    xx=np.linspace(g.U.min(),g.U.max(),200)
    ax.plot(xx,c.q_intercept_a+c.q_slope_b*xx,color=color,lw=1.5)
    ax.scatter(g.U,g.q_X,color=color,marker=marker,s=28,edgecolors='white',linewidths=.4,label=rf'$k={c.component}$',zorder=3)
    bars.bar(c.component,c.q_r_squared,color=color,width=.65)
    bars.text(c.component,c.q_r_squared+.025,f'{c.q_r_squared:.3f}',ha='center',fontsize=9)
ax.set(xlabel='Median RNA UMIs/cell',ylabel=r'$q_k$',ylim=(0,None))
ax.legend(frameon=False,ncol=3,fontsize=10)
bars.set(xlabel='Component',ylabel=r'$R^2$',ylim=(0,1.12),xticks=range(1,7))
for label,x,y in [('A',.035,.98),('B',.695,.98),('C',.035,.295),('D',.695,.295)]:
    fig.text(x,y,label,fontsize=22,fontweight='bold',va='top')
fig.subplots_adjust(left=.09,right=.98,bottom=.06,top=.95)
for extension in ['png','pdf']:
    fig.savefig(F/f'figure_S1.{extension}',dpi=220)
plt.close(fig)
print('Generated',F/'figure_S1.pdf')
