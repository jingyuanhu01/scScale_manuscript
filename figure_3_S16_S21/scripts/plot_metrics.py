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
  ['DPT Spearman ρ','DPT concordance index','DPT 2 − NRMSE','Representation information']),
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
            x=d.umi_level.to_numpy()
            information=d.global_rna_information.to_numpy()
            metric=d.metric_value.to_numpy()
            if metric_id=='04_04':metric=2-metric
            # Match the original overlay: each series is min–max scaled across depths.
            def normalize(values):
                assert np.isfinite(values).all() and np.ptp(values)>0
                return (values-values.min())/np.ptp(values)
            for values,color,marker,ls,label in [
                (metric,'#263238','s','--','Task metric'),
                (information,'#B2182B','o','-','Global RNA information')]:
                ax.plot(x,normalize(values),color=color,marker=marker,ls=ls,lw=1.5,ms=3.5,
                        mfc='white' if marker=='s' else color,mew=.7,label=label)
            correlation=float(np.corrcoef(information,metric)[0,1])
            assert np.isclose(correlation,float(cards.loc[metric_id,'pearson_r']),atol=1e-10)
            ax.text(.97,.07,f'$r = {correlation:.2f}$',ha='right',transform=ax.transAxes,fontsize=9,
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=1.5))
            ax.set_title(title,loc='left',fontsize=10,pad=9)
            ax.text(-.14,1.08,chr(65+row*4+col),transform=ax.transAxes,fontweight='bold',fontsize=11)
            ax.set(xlim=(0,460),ylim=(-.04,1.04),xticks=[0,100,200,300,400],yticks=[0,.5,1])
            ax.tick_params(labelsize=8,length=3)
            ax.grid(axis='y',color='#E5E7EB',lw=.6)

    fig.subplots_adjust(left=.08,right=.985,bottom=.07,top=.90,wspace=.34,hspace=.85)
    for row,(task,_,_) in enumerate(SELECTION):
        pos=axes[row,0].get_position()
        fig.text(.06,pos.y1+.037,task,color=colors[row],fontsize=12,fontweight='bold')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False,fontsize=11)
    fig.supxlabel('Median UMI/cell',y=.025,fontsize=12)
    fig.supylabel('Normalized value (min–max)',x=.012,fontsize=11)
    save(fig,Path(out),'FigureS16',png)
