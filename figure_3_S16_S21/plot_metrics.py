"""Render only the five final task-metric figures."""
import math, textwrap
from plot_style import *

def main(out,png=False):
    cards=read('08','05_all_metric_pearson_cards.csv').sort_values(['task_order','card_order'])
    series=read('08','05_all_metric_depth_series.csv.gz')
    names=['Clustering','Cell-type separation','Differential expression','Trajectory','Coexpression networks']
    slugs=['clustering','cell_type_separation','differential_expression','trajectory','coexpression_networks']
    manifest=[]
    for k,(task,group) in enumerate(cards.groupby('task',sort=False)):
     rows=math.ceil(len(group)/4)
     fig,axes=plt.subplots(rows,4,figsize=(16,rows*3.5+1.0),squeeze=False)
     for i,card in enumerate(group.itertuples(index=False)):
      ax=axes.flat[i]; d=series[series.metric_id==card.metric_id].sort_values('umi_level')
      for col,color,marker,ls,label in [('global_rna_information','#B2182B','o','-','Global RNA information'),('metric_value_oriented','#263238','s','--','Task metric')]:
       y=d[col].to_numpy(); y=(y-y.min())/np.ptp(y)
       ax.plot(d.umi_level,y,color=color,marker=marker,ls=ls,lw=1.6,ms=3.5,mfc='white' if marker=='s' else color,mew=.7)
      ax.set_title('\n'.join(textwrap.wrap(card.metric_full_name,32))+f'\nPearson r = {card.pearson_r:.2f}',fontsize=10.5,pad=7)
      ax.text(-.16,1.22,chr(97+i),transform=ax.transAxes,fontweight='bold',fontsize=12)
      ax.set(xlim=(0,460),ylim=(-.04,1.04),xticks=[0,100,200,300,400],yticks=[0,.5,1],xlabel='Median UMI/cell',ylabel='Normalized value')
      ax.tick_params(labelsize=9); ax.grid(axis='y',color='#D9D9D9',lw=.6,alpha=.8)
      ax.spines[['top','right']].set_visible(False)
     for ax in list(axes.flat)[len(group):]: ax.axis('off')
     fig.suptitle(names[k],fontsize=16,y=.985)
     fig.legend(handles=[Line2D([0],[0],color='#B2182B',marker='o',lw=1.6,label='Global RNA information'),Line2D([0],[0],color='#263238',marker='s',mfc='white',ls='--',lw=1.6,label='Task metric')],loc='upper center',bbox_to_anchor=(.5,.95),ncol=2,frameon=False)
     fig.subplots_adjust(left=.06,right=.985,bottom=.065,top=1-1.85/(rows*3.5+1),wspace=.36,hspace=.85)
     stem=f'{k+1:02d}_{slugs[k]}_4col'
     save(fig,out,f'FigureS{k+16}',png)
     manifest.append(dict(task=task,title=names[k],panels=len(group),columns=4,rows=rows,file=stem,metric_ids=group.metric_id.tolist()))
