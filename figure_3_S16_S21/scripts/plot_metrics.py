"""Render the 20 selected metrics as one five-by-four supplementary figure."""
from plot_style import *

# Selection reflects complementary task properties, not correlation strength.
SELECTION = [
 ('Clustering', ['01_02','01_04','01_08','01_01'],
  ['Adjusted Rand index','Cell-type purity','kNN balanced accuracy','Representation information']),
 ('Cell-type separation', ['02_02','02_07','02_11','02_12'],
  ['TCM–TEMRA AUROC','TCM–TEM AUROC','TN–TCM AUROC','TEM–TEMRA AUROC']),
 ('Differential expression', ['03_02','03_04','03_05','03_06'],
  ['Marker-effect Pearson r','Marker average precision','Direction agreement','Top-50 marker recall']),
 ('Trajectory', ['04_02','04_03','04_04','04_01'],
  ['DPT Spearman ρ','DPT concordance index','DPT NRMSE ↓','Representation information']),
 ('Coexpression network', ['05_02','05_04','05_09','05_10'],
  ['All-edge Spearman ρ','Top-edge overlap','Intramodular connectivity r','Module preservation Zsummary']),
]

def main(out,png=False):
    cards=read('08','05_all_metric_pearson_cards.csv').set_index('metric_id')
    series=read('08','05_all_metric_depth_series.csv.gz')
    fig,axes=plt.subplots(5,4,figsize=(12,13.5),sharex=True)
    colors=['#2864A8','#17869E','#B85C43','#7D62A3','#568044']
    for row,(task,ids,titles) in enumerate(SELECTION):
        for col,(metric_id,title) in enumerate(zip(ids,titles)):
            ax=axes[row,col]
            d=series[series.metric_id==metric_id].sort_values('umi_level')
            assert len(d)==int(cards.loc[metric_id,'n_depths'])
            x=d.global_rna_information.to_numpy();x=x/x[-1]
            y=d.metric_value.to_numpy()
            ax.plot(x,y,color=colors[row],marker='o',ms=3.8,lw=1.25,mfc='white',mew=.9)
            correlation=float(np.corrcoef(x,y)[0,1])
            ax.text(.97,.88 if metric_id=='04_04' else .07,f'$r = {correlation:.2f}$',ha='right',transform=ax.transAxes,fontsize=9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1.5))
            ax.set_title(title,loc='left',fontsize=10,pad=9)
            ax.text(-.14,1.08,chr(65+row*4+col),transform=ax.transAxes,fontweight='bold',fontsize=11)
            ax.set_xlim(0,1.03);ax.set_xticks([0,.25,.5,.75,1],['0','.25','.5','.75','1'])
            ax.tick_params(labelsize=8,length=3)
            ax.grid(axis='y',color='#E5E7EB',lw=.6)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.margins(y=.16)
    fig.subplots_adjust(left=.08,right=.985,bottom=.07,top=.94,wspace=.34,hspace=.85)
    for row,(task,_,_) in enumerate(SELECTION):
        pos=axes[row,0].get_position()
        fig.text(.06,pos.y1+.037,task,color=colors[row],fontsize=12,fontweight='bold')
    fig.supxlabel(r'Global RNA information / full-depth information ($I/I^*$)',y=.025,fontsize=12)
    save(fig,Path(out),'FigureS16',png)
