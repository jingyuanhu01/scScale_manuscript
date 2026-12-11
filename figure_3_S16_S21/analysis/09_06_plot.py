"""Render the scVI companion using original panel contracts and fixed seed 0."""
import os,sys,json
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans
from common import *
sys.path.insert(0,str(WORK/'envs/trajectory'))
from trajectory_compat import Slingshot
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
FRACTIONS=(.15,.5,.8,1.)
DIVERGING=LinearSegmentedColormap.from_list('original_deg',['#2453D4','#DCE7FA','#FFFFFF','#F8DDC7','#E87521'])

def clean(ax):ax.set_xticks([]);ax.set_yticks([]);[s.set_visible(False) for s in ax.spines.values()]
def save(fig,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix('.png'),dpi=240,facecolor='white',bbox_inches='tight');fig.savefig(path.with_suffix('.pdf'),facecolor='white',bbox_inches='tight');plt.close(fig)

def main():
    jobs=pd.read_csv(WORK/'manifests/jobs.csv');jobs=jobs[jobs.training_seed==0]
    def folder(cohort,fraction):return output_path(jobs[(jobs.cohort==cohort)&(jobs.view_id==f'snapshot_f{int(round(fraction*100)):03d}')].iloc[0])
    display=original('02_mi_level_task_grid','01_panel_b_umap_clustering.py','original_display')
    net=original('02_mi_level_task_grid','05_plot_preliminary_network_levels.py','original_net_plot')
    net.THRESHOLD = 0.25  # S21 uses its original decoded-network threshold.
    meta=pd.read_csv(WORK/'inputs/native/metadata.csv.gz');labels=meta.Cell_type.to_numpy();times=meta.Time_point.to_numpy()
    umaps=[np.load(folder('native',f)/'umap.npy') for f in FRACTIONS]
    umaps=[display.align_embedding(u,umaps[-1]) for u in umaps];limits=display.common_limits(umaps)
    coords=[]
    for f,u in zip(FRACTIONS,umaps):coords.append(meta[['cell_id','Cell_type','Time_point']].assign(information_fraction=f,umap_1=u[:,0],umap_2=u[:,1]))
    pd.concat(coords).to_csv(WORK/'02_mi_level_task_grid/umap_coordinates.csv.gz',index=False)
    published=pd.read_csv(GRID/'inputs/24_pseudotime/24_frozen_pseudotime_task_basis.csv.gz').set_index('cell_id').loc[meta.cell_id,'Activation_pseudotime'].to_numpy();published=(published-published.min())/np.ptp(published)
    trees=[];exports=[]
    for i,u in enumerate(umaps):
        cluster=KMeans(n_clusters=12,n_init=20,random_state=SEED+500+i).fit_predict(u)
        med=np.array([np.median(published[cluster==k]) for k in range(12)]);root=int(med.argmin());model=Slingshot(u,np.eye(12)[cluster],start_node=root)
        edges=[(int(a),int(b)) for a,targets in model.tree.items() for b in targets];assert len(edges)==11
        trees.append((model.cluster_centres,edges,root))
        exports.extend(dict(information_fraction=FRACTIONS[i],source=a,target=b) for a,b in edges)
    pd.DataFrame(exports).to_csv(WORK/'02_mi_level_task_grid/slingshot_edges.csv',index=False)
    markers=pd.read_csv(WORK/'inputs/deg/fixed_markers.csv');genes=pd.read_csv(WORK/'inputs/deg/genes.csv').gene;idx=pd.Index(genes).get_indexer(markers.gene)
    expression=[np.load(folder('deg',f)/'balanced_expression.npz')['expression'][idx] for f in FRACTIONS]
    mean=expression[-1].mean(1,keepdims=True);sd=expression[-1].std(1,keepdims=True);assert (sd>0).all();heatmaps=[(x-mean)/sd for x in expression]
    heatrows=[]
    for f,h in zip(FRACTIONS,heatmaps):
        for j,g in enumerate(markers.gene):
            for k,t in enumerate(TYPES):heatrows.append(dict(information_fraction=f,gene=g,Cell_type=t,z_score=h[j,k]))
    pd.DataFrame(heatrows).to_csv(WORK/'02_mi_level_task_grid/heatmap_values.csv.gz',index=False)
    panel=pd.read_csv(WORK/'inputs/network/frozen_network_nodes.csv');positions={i:np.array([r.network_x,r.network_y]) for i,r in panel.iterrows()};p=np.vstack(list(positions.values()));xp=.06*np.ptp(p[:,0]);yp=.06*np.ptp(p[:,1]);xlim=(p[:,0].min()-xp,p[:,0].max()+xp);ylim=(p[:,1].min()-yp,p[:,1].max()+yp)
    projections=[pd.read_csv(folder('separation',f)/'separation_scores.csv.gz') for f in FRACTIONS]
    pairs=['TN vs TCM','TN vs TEM','TN vs TEMRA'];colors=['#74C476','#FD8D3C','#9E9AC8']
    all_scores=np.concatenate([t.score.to_numpy() for t in projections]);scorelim=max(2.5,np.quantile(abs(all_scores),.995)*1.04)
    fig=plt.figure(figsize=(16,19));outer=fig.add_gridspec(5,5,width_ratios=[1,1,1,1,.65],height_ratios=[1.3,1.8,.85,1.25,1.25],hspace=.17,wspace=.035,left=.065,right=.98,top=.96,bottom=.045)
    top=outer[0,:].subgridspec(2,5,height_ratios=[1,.65],wspace=.55,hspace=.75)
    ax=fig.add_subplot(top[:,0]);ax.axis('off');ax.text(-.08,1.04,'A',fontsize=23,fontweight='bold',transform=ax.transAxes)
    ax.text(.5,.96,'Raw UMI counts',ha='center',fontsize=13);ax.annotate('',(.5,.67),(.5,.86),arrowprops={'arrowstyle':'->','lw':2,'color':'#28748E'});ax.text(.5,.60,'scVI encoder',ha='center',fontsize=13,color='#28748E');ax.text(.5,.46,r'Cell state $z$',ha='center',fontsize=14)
    ax.annotate('',(.5,.26),(.5,.39),arrowprops={'arrowstyle':'->','lw':2,'color':'#4E963B'});ax.text(.5,.19,'Expression decoder',ha='center',fontsize=12,color='#4E963B');ax.text(.5,.01,'Independent fit at each depth\n3 training seeds per view',ha='center',fontsize=10)
    global_curve=pd.read_csv(BASE/'01_information_scaling/inputs/global_rna/07_umi_anchored_curve.csv');selected=pd.read_csv(WORK/'manifests/snapshot_depths.csv');full=float(selected.iloc[-1].target_median_hvg_umi)
    ax=fig.add_subplot(top[:,1]);ax.text(-.22,1.04,'B',fontsize=23,fontweight='bold',transform=ax.transAxes);y=global_curve.I_fitted.to_numpy();zero=np.interp(0,global_curve.U,y);anchor=np.interp(full,global_curve.U,y);ax.plot(global_curve.U,(y-zero)/(anchor-zero),color='black',lw=1.8);ax.set_xlim(0,full);ax.set_title('Global RNA information',fontsize=11);ax.set_xlabel('Median HVG UMI / cell',fontsize=9);ax.set_ylabel(r'Input information / $I^*$',fontsize=9)
    for _,r in selected.iterrows():ax.plot([0,r.target_median_hvg_umi,r.target_median_hvg_umi],[r.target_information_fraction_of_full_depth]*2+[0],':',color='#8D96A6',lw=.9)
    info=pd.read_csv(WORK/'01_information_scaling/information_points.csv.gz');info=info[(info.cohort=='native')&(info.design=='scaling')&(info.target=='scvi_reference')]
    curves_path=WORK/'01_information_scaling/fitted_curves.csv';curves=pd.read_csv(curves_path) if curves_path.exists() else pd.DataFrame(columns=['task','U','I_fitted'])
    for k,(task,title) in enumerate([('clustering','Clustering information'),('pseudotime','Pseudotime information'),('network','Network information')]):
        ax=fig.add_subplot(top[0,k+2]);plot_information(ax,info,curves,task,title)
    ax=fig.add_subplot(top[1,2:]);plot_information(ax,info,curves,'latent','scVI latent-subspace information (30 dimensions)');ax.set_xlabel('Median HVG UMI / cell',fontsize=9)
    for j,f in enumerate(FRACTIONS):
        cell=outer[1,j].subgridspec(4,1,height_ratios=[4,1,1,1],hspace=.03)
        ax=fig.add_subplot(cell[0]);display.draw_umap(ax,umaps[j],labels,times,limits);ax.set_title((r'$I^*$' if f==1 else rf'${f:g}I^*$'),fontsize=23,pad=20)
        if j==0:ax.text(-.23,1.14,'C',fontsize=23,fontweight='bold',transform=ax.transAxes)
        for k,(pair,color) in enumerate(zip(pairs,colors)):
            ax=fig.add_subplot(cell[k+1]);sub=projections[j][projections[j].pair==pair];xx=np.linspace(-scorelim,scorelim,300)
            for label,c in [('TN','#6BAED6'),(pair.split(' vs ')[1],color)]:
                yy=sub.loc[sub.Cell_type==label,'score'].to_numpy();yy=yy[np.isfinite(yy)]
                if len(yy)>20000:yy=np.random.default_rng(SEED).choice(yy,20000,replace=False)
                kde=gaussian_kde(yy)(xx);ax.fill_between(xx,kde,color=c,alpha=.20);ax.plot(xx,kde,color=c,lw=.8)
            ax.text(.02,.66,'TN',transform=ax.transAxes,color='#6BAED6',fontsize=9,fontweight='bold');ax.text(.98,.66,pair.split(' vs ')[1],transform=ax.transAxes,color=color,ha='right',fontsize=9,fontweight='bold');ax.set_xlim(-scorelim,scorelim);clean(ax)
        ax=fig.add_subplot(outer[2,j]);ax.imshow(heatmaps[j].T,cmap=DIVERGING,vmin=-3,vmax=3,aspect='auto',interpolation='nearest');clean(ax)
        for k in range(5):ax.add_patch(plt.Rectangle((k*20-.5,k-.5),20,1,fill=False,edgecolor='black',lw=.4))
        ax=fig.add_subplot(outer[3,j]);u=umaps[j];order=np.random.default_rng(SEED+41).permutation(len(u));ax.scatter(u[order,0],u[order,1],c=published[order],cmap='viridis',vmin=0,vmax=1,s=18,alpha=.12,lw=0,rasterized=True);centers,edges,root=trees[j]
        for a,b in edges:ax.plot(centers[[a,b],0],centers[[a,b],1],color='#C43C4E',lw=2.6)
        ax.scatter(*centers[root],s=55,facecolor='white',edgecolor='#C43C4E',zorder=5);ax.set_xlim(limits[:2]);ax.set_ylim(limits[2:]);clean(ax)
        ax=fig.add_subplot(outer[4,j]);corr=np.load(folder('network',f)/'panel_correlation.npy');net.draw_network(ax,net.threshold_graph(corr),positions,panel.module.to_numpy(),xlim,ylim)
    for row,label in [(1,'Clustering'),(2,'DEG'),(3,'Trajectory'),(4,'Coexpression Network')]:
        bounds=outer[row,0].get_position(fig);fig.text(.025,(bounds.y0+bounds.y1)/2,label,rotation=90,ha='center',va='center',fontsize=17)
    ax=fig.add_subplot(outer[1,4]);ax.axis('off')
    for k,t in enumerate(display.TIME_ORDER):ax.text(.10+k*.19,.85,t,fontsize=8,ha='center',transform=ax.transAxes)
    for i,label in enumerate(TYPES):
        for k,t in enumerate(display.TIME_ORDER):ax.scatter(.10+k*.19,.76-i*.105,s=20,color=display.CELL_TYPE_TIME_COLORS[label][t],transform=ax.transAxes)
        ax.text(.80,.76-i*.105,label,fontsize=9,va='center',transform=ax.transAxes)
    ax=fig.add_subplot(outer[2,4]);ax.axis('off')
    for i,t in enumerate(TYPES):ax.text(.02,.9-i*.2,t,fontsize=10,transform=ax.transAxes)
    cax=ax.inset_axes([.55,.04,.12,.92]);fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(-3,3),cmap=DIVERGING),cax=cax,ticks=[-3,0,3],label='Gene expression z-score')
    ax=fig.add_subplot(outer[3,4]);ax.axis('off');cax=ax.inset_axes([.28,.15,.10,.70]);fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,1),cmap='viridis'),cax=cax,ticks=[0,.5,1],label='Activation pseudotime')
    ax=fig.add_subplot(outer[4,4]);ax.axis('off');handles=[Line2D([],[],marker='o',lw=0,color=net.PALETTE[k],label=v) for k,v in net.MODULE_NAMES.items()];handles += [Line2D([],[],color=net.POSITIVE_EDGE_COLOR,label='Positive correlation'),Line2D([],[],color=net.NEGATIVE_EDGE_COLOR,label='Negative correlation')];ax.legend(handles=handles,loc='center left',fontsize=8,frameon=False)
    fig.suptitle('Biological task recovery through scVI',fontsize=19,y=.995)
    fig.text(.065,.014,'Columns: original input-RNA MI levels. Display: prespecified seed 0. Trajectory color: published activation pseudotime. Network: decoded coexpression.',fontsize=9)
    save(fig,WORK/'04_final_figures/figure3_scvi_companion')
    dump(WORK/'04_final_figures/plot_manifest.json',dict(training_seed=0,column_axis='original global RNA information',heatmap_scale='scVI full-query anchor gene mean/SD',trajectory_color='published activation pseudotime',trajectory_backbone='Slingshot MST on independently generated scVI UMAP',network_positions='original frozen layout',network_threshold=.25))

def plot_information(ax,info,curves,task,title):
    d=info[info.task==task].groupby(['depth_index','view_id']).agg(U=('U','mean'),I=('I_empirical','mean')).reset_index();s=d.groupby('depth_index').agg(U=('U','mean'),I=('I','mean'),sd=('I','std')).fillna(0);ax.errorbar(s.U,s.I,yerr=s.sd,fmt='o',ms=3,color='#28748E',elinewidth=.8,capsize=2)
    c=curves[curves.task==task]
    if len(c):ax.plot(c.U,c.I_fitted,color='#28748E',lw=1.3)
    ax.set_title(title,fontsize=9);ax.set_ylabel('Information (nats)',fontsize=8);ax.tick_params(labelsize=8);ax.set_ylim(bottom=0)

if __name__=='__main__':main()
