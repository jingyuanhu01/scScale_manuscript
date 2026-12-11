"""Assemble Figure 3 from the frozen final plotting values."""
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from plot_style import *

def information(ax,task):
 g=read('02','07_umi_anchored_curve.csv');p=read('02','07_empirical_umi_summary.csv');par=read('02','07_umi_anchored_parameters.csv').set_index('parameter').estimate
 zero=np.interp(0,g.U,g.I_fitted);span=np.interp(441,g.U,g.I_fitted)-zero
 depths=[np.interp(zero+f*span,g.I_fitted,g.U) for f in FRACTIONS]
 if task=='global':
  x=g.U;y=(g.I_fitted-zero)/span;px=p.U;py=(p.I_mean-zero)/span;sd=p.I_sd/span;inf=(par.I_infinity-zero)/span;levels=FRACTIONS;title='Global RNA information'
 else:
  p=read('02',f'05_{task}_mi_points.csv');c=read('02',f'05_{task}_curve.csv');par=read('02',f'05_{task}_parameters.csv').set_index('parameter').estimate
  n=np.interp(p.U.max(),c.U,c.I_fitted);s=p.groupby('U').I_empirical.agg(['mean','std']).fillna(0)
  x=c.U;y=c.I_fitted/n;px=s.index;py=s['mean']/n;sd=s['std']/n;inf=par.I_infinity/n;levels=[np.interp(u,c.U,c.I_fitted)/n for u in depths];title={'clustering':'Clustering','pseudotime':'Pseudotime','network':'Network'}[task]
 ax.plot(x,y,c='#111827',lw=1.5);ax.errorbar(px,py,yerr=sd,fmt='o',ms=2,mfc='white',mec='#111827',mew=.5,ecolor='#6B7280',elinewidth=.5)
 for u,v in zip(depths,levels):ax.plot([0,u,u],[v,v,0],':',c='#2563EB' if u==depths[-1] else '#8C91A0',lw=.8)
 ax.axhline(inf,color='#B84A4A',lw=1.7);ax.set(xlim=(0,455),ylim=(0,max(1.39,inf*1.08)),title=title,xlabel='Median UMI per cell (HVG)')
 ax.set_xticks(np.round(depths));ax.set_yticks(sorted(set(round(float(v),2) for v in levels)|{round(float(inf),2)}));ax.tick_params(labelsize=7,length=2,pad=1);ax.xaxis.label.set_size(8)
 if task=='global':ax.text(1.02,1, r'$I^*$',transform=ax.get_yaxis_transform(),fontsize=10);ax.text(1.02,inf,r'$I_\infty$',transform=ax.get_yaxis_transform(),color='#B84A4A',fontsize=10)

def recovery(ax,stage,file,prefix,ylabel):
 t=read(stage,file)
 ax.plot(t.information_fraction,t[prefix+'_mean'],c='#111827',lw=1.5)
 ax.errorbar(t.information_fraction,t[prefix+'_mean'],yerr=t[prefix+'_sd'],fmt='o',ms=3,mfc='white',mec='#111827',mew=.5,ecolor='#6B7280',elinewidth=.5)
 for f in FRACTIONS:ax.axvline(f,c='#9CA3AF',ls=':',lw=.6,zorder=0)
 ax.set(xlim=(0,1.04),ylim=(0,1.04),xlabel='Global RNA\ninformation '+r'$(I/I^*)$',ylabel=ylabel)
 ax.set_xticks(FRACTIONS,['0.15','0.5','0.8','1']);ax.set_yticks([0,.25,.5,.75,1]);ax.tick_params(labelsize=7,length=2,pad=1);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)

def deg(ax,cax):
 t=read('06','detection.csv.gz');probs=t.pivot(index='gene',columns='target_global_mi',values='detection_probability');mi=probs.columns.to_numpy();meta=t.drop_duplicates('gene').set_index('gene')
 order=meta[['direction','i50','reference_t']].join(probs.mean(1).rename('mean')).sort_values(['direction','i50','mean','reference_t'],ascending=[False,True,False,False])
 genes=list(order.index[order.direction=='Up'])+list(order.index[order.direction=='Down']);nup=int((order.direction=='Up').sum());ndown=len(genes)-nup
 z=probs.loc[genes].to_numpy()*np.sign(meta.loc[genes].reference_logFC.to_numpy())[:,None];x=mi/mi[-1];mids=(x[:-1]+x[1:])/2;edges=np.r_[x[0]-(mids[0]-x[0]),mids,x[-1]+(x[-1]-mids[-1])]
 cmap=LinearSegmentedColormap.from_list('detection',['#2D6FA3','#FFFFFF','#C94F37'])
 im=ax.pcolormesh(edges,np.arange(len(genes)+1),z,cmap=cmap,vmin=-1,vmax=1,rasterized=True);ax.invert_yaxis();ax.axhline(nup,c='white',lw=1)
 ax.set_yticks([nup/2,nup+ndown/2],[f'Upregulated\n({nup:,})',f'Downregulated\n({ndown:,})']);ax.tick_params(axis='y',length=0,labelsize=8);ax.set_xticks([.25,.5,.75,1],[r'$0.25I^*$',r'$0.5I^*$',r'$0.75I^*$',r'$I^*$']);ax.set_xlabel('Global RNA information');ax.tick_params(axis='x',labelsize=8)
 for sp in ax.spines.values():sp.set_visible(False)
 cb=ax.figure.colorbar(im,cax=cax,ticks=[-1,-.5,0,.5,1]);cb.set_ticklabels(['1','0.5','0','0.5','1']);cb.set_label('Detection probability',fontsize=8);cb.ax.tick_params(labelsize=7);cb.outline.set_visible(False)
 cax.text(.5,1.02,'Up',ha='center',transform=cax.transAxes,color='#C94F37',fontsize=7);cax.text(.5,-.06,'Down',ha='center',transform=cax.transAxes,color='#2D6FA3',fontsize=7)

def pathways(ax):
 t=read('07','detection.csv.gz');par=read('07','parameters.csv').set_index('parameter').estimate
 names=['Allograft Rejection','Oxidative Phosphorylation','mTORC1 Signaling','G2-M Checkpoint','Myc Targets V2','Androgen Response'];colors=['#2864A8','#17869E','#E07A1F','#C44E7A','#718238','#7651B5'];labels=['Allograft rejection','Oxidative phosphorylation','mTORC1 signaling','G2–M checkpoint','MYC targets V2','Androgen response']
 star=float(t[t.fraction==1].global_mi_fitted.iloc[0]);inf=float(par.I_infinity/star)
 for name,d in t.groupby('pathway',sort=False):
  d=d.sort_values('global_mi_fitted');ax.plot(d.global_mi_fitted/star,d.detection_probability,c=colors[names.index(name)] if name in names else '#C9CDD2',lw=1.1 if name in names else .6,alpha=1 if name in names else .62,marker='o' if name in names else None,ms=3.5,mfc='white',mew=.8,zorder=3 if name in names else 1)
 for v,ls in [(1,':'),(inf,'--')]:ax.axvline(v,c='#343A40',lw=.8,ls=ls)
 ax.set(xlim=(0,inf+.045),ylim=(-.03,1.03),xlabel='Global RNA information',ylabel='Detection probability');ax.set_xticks([0,.25,.5,.75,1,inf],['0',r'$0.25I^*$',r'$0.5I^*$',r'$0.75I^*$',r'$I^*$',rf'$I_\infty={inf:.2f}I^*$']);ax.set_yticks([0,.5,1]);ax.tick_params(labelsize=8);ax.grid(axis='y',lw=.5,color='#E1E5EA')
 handles=[Line2D([],[],c=c,marker='o',mfc='white',ms=4,lw=1,label=l) for c,l in zip(colors,labels)]
 ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.26),ncol=2,frameon=False,fontsize=8)

def main(out,png=False):
 fig=plt.figure(figsize=(13,12.3));top=fig.add_gridspec(1,5,left=.07,right=.96,bottom=.79,top=.95,wspace=.55,width_ratios=[1,1.15,.9,.9,.9])
 ax=fig.add_subplot(top[0]);ax.axis('off');ax.text(-.2,1.04,'A',fontsize=17,fontweight='bold',transform=ax.transAxes)
 ax.text(.5,.95,'Full single-cell data\n'+r'$X_{U^*}$',ha='center');ax.text(.05,.63,'Subsample UMI\n'+r'$X_U$',ha='center',fontsize=9);ax.text(.55,.35,'Biological\nrepresentations\n'+r'$f$',ha='center',color='#4D962B',fontsize=11)
 for a,b,color,rad in [((.42,.83),(.05,.75),'#285E80',0),((.05,.52),(.3,.1),'#4D962B',.3),((.75,.82),(.86,.1),'#4D962B',-.3)]:ax.annotate('',b,a,arrowprops={'arrowstyle':'->','color':color,'lw':1.7,'connectionstyle':f'arc3,rad={rad}'})
 ax.text(.5,.02,r'$I[f(X_U), f(X_{U^*})]$',ha='center',fontsize=12)
 for i,t in enumerate(['global','clustering','pseudotime','network']):
  ax=fig.add_subplot(top[i+1]);information(ax,t)
  if i==0:ax.text(-.25,1.04,'B',fontsize=17,fontweight='bold',transform=ax.transAxes)
 coords=read('03','coordinates.csv.gz').rename(columns={'umap_1_aligned':'umap_1','umap_2_aligned':'umap_2','target_information_fraction_of_full_depth':'information_fraction'});frames=[coords[coords.information_fraction==f] for f in FRACTIONS];lim=limits(frames)
 pt=read('04','pseudotime.csv.gz').set_index('cell_id').pseudotime;centres=read('04','centres.csv');edges=read('04','edges.csv');nodes=read('05','nodes.csv');ne=read('05','edges.csv.gz')
 grid=fig.add_gridspec(3,6,left=.07,right=.96,bottom=.29,top=.735,width_ratios=[.75,1,1,1,1,.85],hspace=.45,wspace=.06)
 specs=[('03','ari.csv','ari','ARI'),('04','spearman.csv','spearman',r'Spearman $\rho$'),('05','jaccard.csv','jaccard','Jaccard overlap')]
 for r,(stage,file,prefix,label) in enumerate(specs):
  ax=fig.add_subplot(grid[r,0]);recovery(ax,stage,file,prefix,label)
  if r==0:ax.text(-.35,1.35,'C',fontsize=17,fontweight='bold',transform=ax.transAxes)
  for j,f in enumerate(FRACTIONS):
   ax=fig.add_subplot(grid[r,j+1]);t=frames[j]
   if r==0:
    umap(ax,t,lim,1.8);ax.set_title(r'$I^*$' if f==1 else rf'${f:g}I^*$',fontsize=15,pad=9)
   elif r==1:
    order=np.random.default_rng(SEED+41).permutation(len(t));u=t[['umap_1','umap_2']].to_numpy();p=pt.loc[t.cell_id].to_numpy();ax.scatter(u[order,0],u[order,1],c=p[order],cmap='viridis',vmin=0,vmax=1,s=12,alpha=.07,lw=0,rasterized=True)
    c=centres[centres.information_fraction==f].set_index('cluster_id');e=edges[edges.information_fraction==f]
    for a,b in zip(e.source,e.target):ax.plot(c.loc[[a,b]].umap_1,c.loc[[a,b]].umap_2,c='#C43C4E',lw=2.3)
    root=c[c.is_root].iloc[0];ax.scatter(root.umap_1,root.umap_2,s=22,facecolor='white',edgecolor='#C43C4E',lw=.5,zorder=5);ax.set_xlim(lim[:2]);ax.set_ylim(lim[2:]);clean(ax)
   else:network(ax,nodes,ne[ne.information_fraction==f],size=10)
  ax=fig.add_subplot(grid[r,5])
  if r==0:cell_legend(ax)
  elif r==1:
   ax.axis('off');cax=ax.inset_axes([.25,.1,.10,.8]);cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=cax,ticks=[0,.5,1]);cb.set_label('Activation pseudotime',fontsize=8);cb.ax.tick_params(labelsize=8)
  else:network_legend(ax,6.5)
  bounds=grid[r,0].get_position(fig);fig.text(.02,(bounds.y0+bounds.y1)/2,['Clustering','Trajectory','Coexpression\nnetwork'][r],rotation=90,ha='center',va='center',fontsize=12)
 ax=fig.add_axes([.12,.08,.32,.14]);cax=fig.add_axes([.45,.08,.008,.14]);deg(ax,cax);ax.text(-.20,1.06,'D',fontsize=17,fontweight='bold',transform=ax.transAxes)
 ax=fig.add_axes([.57,.08,.38,.14]);pathways(ax);ax.text(-.17,1.06,'E',fontsize=17,fontweight='bold',transform=ax.transAxes)
 from matplotlib.transforms import Bbox
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 fig.canvas.draw();tight=fig.get_tightbbox(fig.canvas.get_renderer()).padded(.1)
 scale=tight.width/1500
 boxes={'B':(350,0,1500,315),'C':(0,315,1500,1065),'D':(70,1068,780,1380),'E':(780,1068,1500,1445)}
 for label,(x0,y0,x1,y1) in boxes.items():
  box=Bbox.from_extents(tight.x0+x0*scale,max(tight.y0,tight.y1-y1*scale),min(tight.x1,tight.x0+x1*scale),tight.y1-y0*scale)
  fig.savefig(out/f'Figure3{label}.pdf',bbox_inches=box)
  if png:fig.savefig(out/f'Figure3{label}.png',bbox_inches=box,dpi=180)
 plt.close(fig)
