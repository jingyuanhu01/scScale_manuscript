#!/usr/bin/env python3
"""PCA–ADT illustrations and 30-method R² dot heatmap from the saved scScale fits."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,NullFormatter
from matplotlib.colors import LinearSegmentedColormap,Normalize
p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);w=p.parse_args().workspace.resolve()
out=w/'output'/'Figure2';out.mkdir(parents=True,exist_ok=True);data=w/'05_generate_plots/plot_data'
registry=pd.read_csv(w/'inputs/methods.tsv',sep='\t')
for kind in ['points','scores']:
 blocks=[pd.read_csv(w/f'04_fit_models/results/{method}_{kind}.tsv',sep='\t') for method in registry.method]
 pd.concat(blocks,ignore_index=True).to_csv(w/f'04_fit_models/results/all_{kind}.tsv',sep='\t',index=False)
cv=pd.read_csv(data/'extended_curves.tsv',sep='\t');obs=pd.read_csv(data/'pca_adt_observations.tsv',sep='\t');meta=pd.read_csv(data/'pca_adt_metadata.tsv',sep='\t').set_index('axis')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
def draw_pca(ax,axis,label):
 z=cv.query('method=="pca" and group=="main" and target=="ADT" and axis==@axis').sort_values('x')
 m=meta.loc[axis];xlo=0 if axis=='umi' else 100;xhi=5000 if axis=='umi' else 100000
 ax.axvspan(xlo,m.observed_max,color='#EDF4FA',zorder=0)
 ax.axvspan(m.observed_max,xhi,color='#FCF0E7',zorder=0)
 ax.plot(z.x,z.I_fitted/m.ceiling,color='#2467A6',lw=2)
 o=obs.query('axis==@axis');ax.scatter(o.x,o.I_normalized,s=14,color='#BE9300',alpha=.7,zorder=4,edgecolors='none')
 ax.axhline(1,color='#666666',lw=.8);ax.axhline(m.I_star,color='#888888',ls=(0,(5,4)),lw=1)
 ax.axvline(m.observed_max,color='#aaaaaa',ls=(0,(5,4)),lw=1)
 ax.text(1.025,m.I_star,r'$I^*$',transform=ax.get_yaxis_transform(),va='center',fontsize=11)
 ax.set(title=r'$I(\mathrm{RNA},\mathrm{ADT})$',ylim=(0,1.06),xlim=(xlo,xhi),xlabel='Median RNA UMI' if axis=='umi' else 'Number of cells')
 ax.set_yticks([0,.25,.5,.75,1],[r'$0$',r'$0.25\,I_\infty$',r'$0.5\,I_\infty$',r'$0.75\,I_\infty$',r'$I_\infty$'])
 if axis=='cell':
  ax.set_xscale('log');ax.set_xticks([100,1000,4000,16000,100000]);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x/1000:g}k' if x>=1000 else f'{x:g}'));ax.xaxis.set_minor_formatter(NullFormatter())
 else:ax.set_xticks([0,2500,5000],['0','2,500','5,000'])
for axis,label in [('umi','B'),('cell','D')]:
 fig,ax=plt.subplots(figsize=(4.2,3.2));draw_pca(ax,axis,label)
 fig.subplots_adjust(left=.24,right=.88,bottom=.22,top=.88)
 save(fig,f'Figure2_{label}_PCA_ADT');plt.close(fig)

curves=cv;points=pd.read_csv(w/'04_fit_models/results/all_points.tsv',sep='\t')
colors={'pca':'#2467A6','umap':'#D96C38','scvi':'#328B72','scgpt':'#8964AC','geneformer':'#B78D00'}
labels={'pca':'PCA','umap':'UMAP','scvi':'scVI','scgpt':'scGPT','geneformer':'Geneformer'}
tasks={'ADT':'ADT','ATAC':'ATAC','CellType':'Cell type','Stimulation':'Stimulation'}
import subprocess
subprocess.run(['Rscript',str(w/'05_generate_plots/format_C_E.R'),str(w)],check=True)
subprocess.run(['Rscript',str(w/'05_generate_plots/format_F_G.R'),str(w)],check=True)
# H: mean-level in-sample R², independent fits; batch is after participant centering.
s=pd.read_csv(w/'04_fit_models/results/all_scores.tsv',sep='\t').query('group=="main"')
order=pd.read_csv(w/'inputs/display_order.tsv',sep='\t');assert len(s)==270 and len(order)==30
row_keys=[('umi',t) for t in ['ADT','ATAC','CellType','Stimulation']]+[('cell',t) for t in ['ADT','ATAC','CellType','Stimulation']]+[('batch','ADT')]
ypos=[0,1,2,3,4.7,5.7,6.7,7.7,9.4];rowlabels=['ADT','ATAC','Cell type','Stimulation']*2+['ADT']
lookup={(r.axis,r.target,r.method):r.r_squared for r in s.itertuples()}
fig,ax=plt.subplots(figsize=(16,7.1));cmap=LinearSegmentedColormap.from_list('r2',['#6DB6DC','#D7C6C8','#D76249','#B90F2C']);norm=Normalize(0,1)
plotted=[]
for (axis,target),y in zip(row_keys,ypos):
 for x,method in enumerate(order.method):
  value=lookup[(axis,target,method)];assert np.isfinite(value)
  ax.scatter(x,y,s=9+190*np.clip(value,0,1),color=cmap(norm(value)),edgecolors='none',zorder=3)
  plotted.append(dict(method=method,axis=axis,target=target,R2=value))
for y in ypos:ax.axhline(y,color='#eeeeee',lw=.6,zorder=0)
for a,b,title in [(0,4,'Linear'),(5,9,'Manifold\nlearning'),(10,19,'Neural networks'),(20,29,'Foundation models')]:
 ax.text((a+b)/2,-.9,title,ha='center',fontweight='bold',fontsize=23.1)
for x in [4.5,9.5,19.5]:ax.axvline(x,color='#eeeeee',lw=.8)
for y,label in [(1.5,'UMI'),(6.2,'Cell number'),(9.4,'Batch number')]:ax.text(30.1,y,label,ha='left',va='center',fontweight='bold',fontsize=23.1)
ax.set(xlim=(-.6,32.8),ylim=(10.1,-1.3));ax.set_yticks(ypos,rowlabels);ax.set_xticks(range(30),order.label,rotation=60,ha='right',rotation_mode='anchor')
for tick,featured in zip(ax.get_xticklabels(),order.featured):
 if featured:tick.set_fontweight('bold')
ax.tick_params(axis='both',length=0,labelsize=21)
for spine in ax.spines.values():spine.set_visible(False)
handles=[ax.scatter([],[],s=9+190*v,color=cmap(norm(v)),label=f'{v:.2f}',edgecolors='none') for v in [0,.25,.5,.75,1]]
if min(lookup.values()) < -1e-8:fig.text(.07,.008,'Negative R² values use the zero-size/color floor; exact values are retained in the table.',fontsize=16.8)
fig.subplots_adjust(left=.07,right=.98,top=.9,bottom=.32);save(fig,'Figure2_H_R2_heatmap');plt.close(fig)
legend_fig=plt.figure(figsize=(7,.75))
legend_fig.legend(handles=handles,title=r'Goodness of fit $R^2$',loc='center',ncol=5,frameon=False,columnspacing=2.3,handletextpad=.7)
save(legend_fig,'Figure2_H_legend');plt.close(legend_fig)
assert len(list(out.glob('*.png')))==8 and len(list(out.glob('*.pdf')))==8
print('Final submission folder:',out)
