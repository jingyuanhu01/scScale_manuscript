"""Final scVI companion only; reads exported plotting values without model loading."""
import matplotlib as mpl
from matplotlib.colors import Normalize
from plot_style import *

def main(out,png=False,model_name='scVI',stage='09',stem='FigureS21'):
    coords=read(stage,'coordinates.csv.gz');frames=[coords[coords.information_fraction==f] for f in FRACTIONS]
    umaps=[t[['umap_1','umap_2']].to_numpy() for t in frames];bounds=limits(frames)
    pt=read('04','pseudotime.csv.gz').set_index('cell_id').pseudotime;published=pt.loc[frames[0].cell_id].to_numpy()
    centers=read(stage,'centres.csv');edges=read(stage,'edges.csv');trees=[]
    for f in FRACTIONS:
        c=centers[centers.information_fraction==f].sort_values('cluster_id');e=edges[edges.information_fraction==f]
        trees.append((c[['umap_1','umap_2']].to_numpy(),list(zip(e.source,e.target)),int(c.loc[c.is_root,'cluster_id'].iloc[0])))
    panel=read(stage,'network_nodes.csv');net_edges=read(stage,'network_edges.csv.gz')
    network_cutoff=None
    if model_name=='scGPT':
        # Select 10% of all possible full-depth pairs, not 10% of stored edges.
        # Saved edges already exclude |r|<.25; require the selected tail to
        # remain above that floor so missing pairs cannot affect the cutoff.
        full_edges=net_edges.loc[net_edges.information_fraction==1,'correlation'].abs().sort_values(ascending=False)
        keep=int(np.ceil(.10*len(panel)*(len(panel)-1)/2))
        assert len(full_edges)>=keep
        network_cutoff=float(full_edges.iloc[keep-1])
        assert .25<network_cutoff<1
        net_edges=net_edges[net_edges.correlation.abs()>=network_cutoff]
    fig=plt.figure(figsize=(16,14));outer=fig.add_gridspec(4,6,width_ratios=[.82,1,1,1,1,.65],height_ratios=[1.05,1.25,1.25,1.25],hspace=.40,wspace=.035,left=.065,right=.98,top=.94,bottom=.045)
    top=outer[0,:].subgridspec(1,4,wspace=.65)
    global_curve=read('02','07_umi_anchored_curve.csv')
    selected=read(stage,'snapshot_depths.csv');full=float(selected.iloc[-1].target_median_hvg_umi)
    global_y=global_curve.I_fitted.to_numpy();zero=np.interp(0,global_curve.U,global_y)
    anchor=np.interp(full,global_curve.U,global_y)
    info=read(stage,'information.csv.gz');curves=read(stage,'curves.csv')
    tasks=[('clustering','Clustering information'),('pseudotime','Pseudotime information'),
           ('network','Network information'),('latent','Latent-subspace information (30D)')]
    for k,(task,title) in enumerate(tasks):
        ax=fig.add_subplot(top[0,k])
        ax.plot(global_curve.U,(global_y-zero)/(anchor-zero),color='#B2182B',lw=1.8)
        ax.set(xlim=(0,full),ylim=(0,1.05),xlabel='Median HVG UMI / cell')
        ax.set_ylabel(r'Global RNA information / $I^*$',color='#B2182B',fontsize=9)
        ax.tick_params(axis='y',labelcolor='#B2182B',labelsize=8)
        ax.tick_params(axis='x',labelsize=8);ax.xaxis.label.set_size(9)
        for _,r in selected.iterrows():
            ax.axvline(r.target_median_hvg_umi,color='#C5CBD3',ls=':',lw=.7,zorder=0)
        right=ax.twinx();plot_information(right,info,curves,task,title)
        right.set_ylabel(f'{model_name} information (nats)',color='#28748E',fontsize=9)
        right.tick_params(axis='y',labelcolor='#28748E',labelsize=8)
        right.spines['right'].set_visible(True)
        right.spines['right'].set_color('#28748E');ax.spines['left'].set_color('#B2182B')
        if k==0:ax.text(-.22,1.12,'A',fontsize=23,fontweight='bold',transform=ax.transAxes)
    fig.legend(handles=[Line2D([],[],color='#B2182B',lw=1.8,label='Global RNA information (left axis)'),
                        Line2D([],[],color='#28748E',marker='o',lw=1.3,label=f'{model_name} representation information (right axis)')],
               loc='upper center',bbox_to_anchor=(.52,.978),ncol=2,frameon=False,fontsize=10)
    recovery=read(stage,'recovery.csv')
    for row,metric,label in [(1,'adjusted_rand_index','ARI'),(2,'pseudotime_spearman',r'Spearman $\rho$'),(3,'top_edge_overlap_fraction','Top-edge overlap')]:
        ax=fig.add_subplot(outer[row,0]);d=recovery[recovery.metric==metric].sort_values('depth_index')
        x=d.input_rna_information.to_numpy();x=x/x[-1]
        ax.errorbar(x,d.value,yerr=d.thinning_sd,fmt='o-',color='#111827',ms=3,mfc='white',mew=.6,lw=1.2,elinewidth=.7)
        ax.set(xlim=(0,1.04),ylim=(0,1.04),xlabel='Global RNA\ninformation '+r'$(I/I^*)$',ylabel=label)
        ax.set_xticks(FRACTIONS,['.15','.5','.8','1']);ax.set_yticks([0,.5,1])
        ax.tick_params(labelsize=8);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(9)
        for f in FRACTIONS:ax.axvline(f,color='#C5CBD3',ls=':',lw=.7,zorder=0)
        # Leave room between the metric axes and the neighboring snapshot.
        position=ax.get_position();ax.set_position([position.x0,position.y0+.035,position.width*.78,position.height-.07])
        if row==3 and model_name=='scGPT':ax.set_title('Reference: full-depth\nscGPT',fontsize=8,pad=8)
        if row==1:ax.text(-.28,1.30,'B',fontsize=23,fontweight='bold',transform=ax.transAxes)
    for j,f in enumerate(FRACTIONS):
        ax=fig.add_subplot(outer[1,j+1]);umap(ax,frames[j],bounds,size=9.36)
        ax.set_title((r'$I^*$' if f==1 else rf'${f:g}I^*$'),fontsize=23,pad=4)
        ax=fig.add_subplot(outer[2,j+1]);u=umaps[j];order=np.random.default_rng(SEED+41).permutation(len(u));ax.scatter(u[order,0],u[order,1],c=published[order],cmap='viridis',vmin=0,vmax=1,s=18,alpha=.12,lw=0,rasterized=True);centers,edges,root=trees[j]
        for a,b in edges:ax.plot(centers[[a,b],0],centers[[a,b],1],color='#C43C4E',lw=2.6)
        ax.scatter(*centers[root],s=55,facecolor='white',edgecolor='#C43C4E',zorder=5);ax.set_xlim(bounds[:2]);ax.set_ylim(bounds[2:]);clean(ax)
        ax=fig.add_subplot(outer[3,j+1]);network(ax,panel,net_edges[net_edges.information_fraction==f],size=34,opacity_cutoff=network_cutoff)
    for row,label in [(1,'Clustering'),(2,'Trajectory'),(3,'Coexpression Network')]:
        bounds=outer[row,0].get_position(fig);fig.text(.025,(bounds.y0+bounds.y1)/2,label,rotation=90,ha='center',va='center',fontsize=17)
    ax=fig.add_subplot(outer[1,5]);ax.axis('off')
    for k,t in enumerate(TIMES):ax.text(.10+k*.19,.85,t,fontsize=8,ha='center',transform=ax.transAxes)
    for i,label in enumerate(TYPES):
        for k,t in enumerate(TIMES):ax.scatter(.10+k*.19,.76-i*.105,s=20,color=COLORS[label][TIMES.index(t)],transform=ax.transAxes)
        ax.text(.80,.76-i*.105,label,fontsize=9,va='center',transform=ax.transAxes)
    ax=fig.add_subplot(outer[2,5]);ax.axis('off');cax=ax.inset_axes([.28,.15,.10,.70]);fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=cax,ticks=[0,.5,1],label='Activation pseudotime')
    ax=fig.add_subplot(outer[3,5]);ax.axis('off');handles=[Line2D([],[],marker='o',lw=0,color=PALETTE[k],label=v) for k,v in MODULE_NAMES.items()];handles += [Line2D([],[],color='#2e8b57',label='Positive correlation'),Line2D([],[],color='#d1495b',label='Negative correlation')];ax.legend(handles=handles,loc='center left',fontsize=8,frameon=False)
    if network_cutoff is not None:
        ax.text(.02,.12,f'All depths: |r| ≥ {network_cutoff:.3f}\nCutoff: full-depth top 10%\nOpacity increases with |r|',transform=ax.transAxes,fontsize=8,va='top')
    fig.suptitle(f'Biological task recovery through {model_name}',fontsize=19,y=.995)
    display='prespecified seed 0' if model_name=='scVI' else 'frozen pretrained model; fixed layout seeds'
    fig.text(.065,.014,f'Snapshot columns: original input-RNA MI levels. Display: {display}. Trajectory color: published activation pseudotime. Network: decoded coexpression.',fontsize=9)
    save(fig,out,stem,png)

def plot_information(ax,info,curves,task,title):
    d=info[info.task==task].groupby(['depth_index','view_id']).agg(U=('U','mean'),I=('I_empirical','mean')).reset_index();s=d.groupby('depth_index').agg(U=('U','mean'),I=('I','mean'),sd=('I','std')).fillna(0);ax.errorbar(s.U,s.I,yerr=s.sd,fmt='o',ms=3,color='#28748E',elinewidth=.8,capsize=2)
    c=curves[curves.task==task]
    if len(c):ax.plot(c.U,c.I_fitted,color='#28748E',lw=1.3)
    ax.set_title(title,fontsize=9);ax.set_ylabel('Information (nats)',fontsize=8);ax.tick_params(labelsize=8);ax.set_ylim(bottom=0)
