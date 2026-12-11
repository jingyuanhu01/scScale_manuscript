"""Final scVI companion only; reads exported plotting values without model loading."""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap, Normalize
from plot_style import *
DIVERGING=LinearSegmentedColormap.from_list('original_deg',['#2453D4','#DCE7FA','#FFFFFF','#F8DDC7','#E87521'])

def main(out,png=False):
    coords=read('09','coordinates.csv.gz');frames=[coords[coords.information_fraction==f] for f in FRACTIONS]
    umaps=[t[['umap_1','umap_2']].to_numpy() for t in frames];bounds=limits(frames)
    pt=read('04','pseudotime.csv.gz').set_index('cell_id').pseudotime;published=pt.loc[frames[0].cell_id].to_numpy()
    centers=read('09','centres.csv');edges=read('09','edges.csv');trees=[]
    for f in FRACTIONS:
        c=centers[centers.information_fraction==f].sort_values('cluster_id');e=edges[edges.information_fraction==f]
        trees.append((c[['umap_1','umap_2']].to_numpy(),list(zip(e.source,e.target)),int(c.loc[c.is_root,'cluster_id'].iloc[0])))
    h=read('09','heatmap.csv.gz');genes=h.gene.drop_duplicates();heatmaps=[h[h.information_fraction==f].pivot(index='gene',columns='Cell_type',values='z_score').loc[genes,list(TYPES)].to_numpy() for f in FRACTIONS]
    panel=read('09','network_nodes.csv');net_edges=read('09','network_edges.csv.gz')
    densities=read('09','densities.csv.gz');scorelim=float(abs(densities.x).max())
    pairs=['TN vs TCM','TN vs TEM','TN vs TEMRA'];colors=['#74C476','#FD8D3C','#9E9AC8']
    fig=plt.figure(figsize=(16,19));outer=fig.add_gridspec(5,5,width_ratios=[1,1,1,1,.65],height_ratios=[1.3,1.8,.85,1.25,1.25],hspace=.32,wspace=.035,left=.065,right=.98,top=.96,bottom=.045)
    top=outer[0,:].subgridspec(2,5,height_ratios=[1,.65],wspace=.55,hspace=.75)
    ax=fig.add_subplot(top[:,0]);ax.axis('off');ax.text(-.08,1.04,'A',fontsize=23,fontweight='bold',transform=ax.transAxes)
    ax.text(.5,.96,'Raw UMI counts',ha='center',fontsize=13);ax.annotate('',(.5,.67),(.5,.86),arrowprops={'arrowstyle':'->','lw':2,'color':'#28748E'});ax.text(.5,.60,'scVI encoder',ha='center',fontsize=13,color='#28748E');ax.text(.5,.46,r'Cell state $z$',ha='center',fontsize=14)
    ax.annotate('',(.5,.26),(.5,.39),arrowprops={'arrowstyle':'->','lw':2,'color':'#4E963B'});ax.text(.5,.19,'Expression decoder',ha='center',fontsize=12,color='#4E963B');ax.text(.5,.01,'Independent fit at each depth\n3 training seeds per view',ha='center',fontsize=10)
    global_curve=read('02','07_umi_anchored_curve.csv');selected=read('09','snapshot_depths.csv');full=float(selected.iloc[-1].target_median_hvg_umi)
    ax=fig.add_subplot(top[:,1]);ax.text(-.22,1.04,'B',fontsize=23,fontweight='bold',transform=ax.transAxes);y=global_curve.I_fitted.to_numpy();zero=np.interp(0,global_curve.U,y);anchor=np.interp(full,global_curve.U,y);ax.plot(global_curve.U,(y-zero)/(anchor-zero),color='black',lw=1.8);ax.set_xlim(0,full);ax.set_title('Global RNA information',fontsize=11);ax.set_xlabel('Median HVG UMI / cell',fontsize=9);ax.set_ylabel(r'Input information / $I^*$',fontsize=9)
    for _,r in selected.iterrows():ax.plot([0,r.target_median_hvg_umi,r.target_median_hvg_umi],[r.target_information_fraction_of_full_depth]*2+[0],':',color='#8D96A6',lw=.9)
    info=read('09','information.csv.gz');curves=read('09','curves.csv')
    for k,(task,title) in enumerate([('clustering','Clustering information'),('pseudotime','Pseudotime information'),('network','Network information')]):
        ax=fig.add_subplot(top[0,k+2]);plot_information(ax,info,curves,task,title)
    ax=fig.add_subplot(top[1,2:]);plot_information(ax,info,curves,'latent','scVI latent-subspace information (30 dimensions)');ax.set_xlabel('Median HVG UMI / cell',fontsize=9)
    for j,f in enumerate(FRACTIONS):
        cell=outer[1,j].subgridspec(4,1,height_ratios=[4,1,1,1],hspace=.03)
        ax=fig.add_subplot(cell[0]);umap(ax,frames[j],bounds,size=9.36);ax.set_title((r'$I^*$' if f==1 else rf'${f:g}I^*$'),fontsize=23,pad=4)
        if j==0:ax.text(-.23,1.14,'C',fontsize=23,fontweight='bold',transform=ax.transAxes)
        for k,(pair,color) in enumerate(zip(pairs,colors)):
            ax=fig.add_subplot(cell[k+1]);sub=densities[(densities.information_fraction==f)&(densities.pair==pair)]
            for label,c in [('TN','#6BAED6'),(pair.split(' vs ')[1],color)]:
                d=sub[sub.Cell_type==label];ax.fill_between(d.x,d.density,color=c,alpha=.20);ax.plot(d.x,d.density,color=c,lw=.8)
            ax.text(.02,.66,'TN',transform=ax.transAxes,color='#6BAED6',fontsize=9,fontweight='bold');ax.text(.98,.66,pair.split(' vs ')[1],transform=ax.transAxes,color=color,ha='right',fontsize=9,fontweight='bold');ax.set_xlim(-scorelim,scorelim);clean(ax)
        ax=fig.add_subplot(outer[2,j]);ax.imshow(heatmaps[j].T,cmap=DIVERGING,vmin=-3,vmax=3,aspect='auto',interpolation='nearest');clean(ax)
        for k in range(5):ax.add_patch(plt.Rectangle((k*20-.5,k-.5),20,1,fill=False,edgecolor='black',lw=.4))
        ax=fig.add_subplot(outer[3,j]);u=umaps[j];order=np.random.default_rng(SEED+41).permutation(len(u));ax.scatter(u[order,0],u[order,1],c=published[order],cmap='viridis',vmin=0,vmax=1,s=18,alpha=.12,lw=0,rasterized=True);centers,edges,root=trees[j]
        for a,b in edges:ax.plot(centers[[a,b],0],centers[[a,b],1],color='#C43C4E',lw=2.6)
        ax.scatter(*centers[root],s=55,facecolor='white',edgecolor='#C43C4E',zorder=5);ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);clean(ax)
        ax=fig.add_subplot(outer[4,j]);network(ax,panel,net_edges[net_edges.information_fraction==f],size=34)
    for row,label in [(1,'Clustering'),(2,'DEG'),(3,'Trajectory'),(4,'Coexpression Network')]:
        bounds=outer[row,0].get_position(fig);fig.text(.025,(bounds.y0+bounds.y1)/2,label,rotation=90,ha='center',va='center',fontsize=17)
    ax=fig.add_subplot(outer[1,4]);ax.axis('off')
    for k,t in enumerate(TIMES):ax.text(.10+k*.19,.85,t,fontsize=8,ha='center',transform=ax.transAxes)
    for i,label in enumerate(TYPES):
        for k,t in enumerate(TIMES):ax.scatter(.10+k*.19,.76-i*.105,s=20,color=COLORS[label][TIMES.index(t)],transform=ax.transAxes)
        ax.text(.80,.76-i*.105,label,fontsize=9,va='center',transform=ax.transAxes)
    ax=fig.add_subplot(outer[2,4]);ax.axis('off')
    for i,t in enumerate(TYPES):ax.text(.02,.9-i*.2,t,fontsize=10,transform=ax.transAxes)
    cax=ax.inset_axes([.55,.04,.12,.92]);fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-3,3),cmap=DIVERGING),cax=cax,ticks=[-3,0,3],label='Gene expression z-score')
    ax=fig.add_subplot(outer[3,4]);ax.axis('off');cax=ax.inset_axes([.28,.15,.10,.70]);fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=cax,ticks=[0,.5,1],label='Activation pseudotime')
    ax=fig.add_subplot(outer[4,4]);ax.axis('off');handles=[Line2D([],[],marker='o',lw=0,color=PALETTE[k],label=v) for k,v in MODULE_NAMES.items()];handles += [Line2D([],[],color='#2e8b57',label='Positive correlation'),Line2D([],[],color='#d1495b',label='Negative correlation')];ax.legend(handles=handles,loc='center left',fontsize=8,frameon=False)
    fig.suptitle('Biological task recovery through scVI',fontsize=19,y=.995)
    fig.text(.065,.014,'Columns: original input-RNA MI levels. Display: prespecified seed 0. Trajectory color: published activation pseudotime. Network: decoded coexpression.',fontsize=9)
    save(fig,out,'FigureS21',png)

def plot_information(ax,info,curves,task,title):
    d=info[info.task==task].groupby(['depth_index','view_id']).agg(U=('U','mean'),I=('I_empirical','mean')).reset_index();s=d.groupby('depth_index').agg(U=('U','mean'),I=('I','mean'),sd=('I','std')).fillna(0);ax.errorbar(s.U,s.I,yerr=s.sd,fmt='o',ms=3,color='#28748E',elinewidth=.8,capsize=2)
    c=curves[curves.task==task]
    if len(c):ax.plot(c.U,c.I_fitted,color='#28748E',lw=1.3)
    ax.set_title(title,fontsize=9);ax.set_ylabel('Information (nats)',fontsize=8);ax.tick_params(labelsize=8);ax.set_ylim(bottom=0)
