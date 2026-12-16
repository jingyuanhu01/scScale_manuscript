import os
inputs=os.environ.get('FIG4_TABLES','data')
assert inputs in ('data','refit')
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
base=Path(__file__).resolve().parents[1]
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False})
def read(name):
    with (base/inputs/(name+'.csv')).open() as f:return list(csv.DictReader(f))
tables=[(read('pretraining_cell_mi_points_all_methods'),read('pretraining_cell_scaling_curves')),
        (read('pretraining_umi_mi_points'),read('pretraining_umi_anchored_curves'))]
methods=['pca','scvi','scgpt','geneformer']
colors=['#28649A','#38866B','#8965A8','#B38A14']
targets=['ADT','ATAC','CellType','Stimulation']
labels=['Protein (ADT)','Chromatin (ATAC)','Cell type','Stimulation']
fig=plt.figure(figsize=(15.4,8.1))
for k,(pts,curves) in enumerate(tables):
    assert len(pts)==[672,336][k]
    left=.069+.476*k
    fig.text(left,.962,['A   Pretraining cell count','B   Pretraining RNA depth'][k],fontsize=16,weight='bold',va='center')
    fig.text(left+.219,.026,['Pretraining cells (millions)','Median pretraining RNA UMI per cell'][k],ha='center',fontsize=13)
    grid=fig.add_gridspec(4,4,left=left,right=left+.438,top=.85,bottom=.104,wspace=.18,hspace=.34)
    for i,t in enumerate(targets):
        ymax=max(float(r[key]) for table in tables for data,key in zip(table,['I_heldout','I_fitted']) for r in data if r['target']==t)
        for j,(method,color) in enumerate(zip(methods,colors)):
            ax=fig.add_subplot(grid[i,j])
            if i==0:ax.set_title(['PCA','scVI','scGPT','Geneformer'][j],weight='bold',pad=25,fontsize=11,color=color)
            if j==0:ax.text(0,1.025,labels[i],transform=ax.transAxes,fontsize=10,va='bottom',weight='bold')
            def selected(data):return [r for r in data if r['target']==t and r['method']==method]
            subset=selected(pts)
            keys={(r[['pretraining_cells','retention_rate'][k]],int(r[['sampling_seed','pretraining_seed'][k]])) for r in subset}
            assert len(keys)==len(subset)==[42,21][k] and {s for x,s in keys}=={0,1,2}
            def series(rows,x,y):
                a=np.array([(float(r[x]),float(r[y])) for r in rows])
                assert np.isfinite(a).all()
                return a[:,0]/[1e6,1][k],a[:,1]
            x,y=series(subset,['pretraining_cells','U_fit'][k],'I_heldout')
            u,v=series(selected(curves),['pretraining_cells','U'][k],'I_fitted')
            if not k:assert max(x)==12.8
            ax.set_ylim(0,ymax*1.09)
            ax.set_axisbelow(True);ax.grid(axis='y',color='#e3e7ea',lw=.65)
            ax.plot(u,v,color=color,lw=1.65)
            ax.scatter(x,y,s=13,color=color,alpha=.68,edgecolors='white',linewidths=.3,zorder=3,clip_on=False)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_xlim(-.22,13.3) if not k else ax.set_xlim(0,max(u)*1.05)
            if not k:ax.set_xticks([0,6.4,12.8],['0','6.4','12.8'])
            else:ax.set_xticks([0,2000,4000],['0','2,000','4,000'])
            ax.tick_params(labelsize=9,labelbottom=i==3,labelleft=j==0,length=3)
fig.text(.012,.478,'Information score',rotation=90,va='center',fontsize=13)
for ext in ['pdf','svg','png']:fig.savefig(base/'final'/f'FigureS19.{ext}',dpi=300)
fig.savefig(base/'final'/'FigureS19_review.png',dpi=85)
plt.close(fig)
