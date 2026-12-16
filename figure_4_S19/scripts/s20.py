from pathlib import Path
import csv, json, textwrap, re
from collections import Counter
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
base=Path(__file__).resolve().parents[1]
data=base/'data/s20'
out=base/'final';out.mkdir(exist_ok=True)
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(15,13.65))
def label(x,y,s,size=11,bold=False,**kw):
    fig.text(x/15,1-y/13.65,s,va='top',fontsize=size,weight='bold' if bold else 'normal',**kw)
def axes(x,y,w,h):
    return fig.add_axes([x/15,1-(y+h)/13.65,w/15,h/13.65])
def rows(f):
    with open(data/f) as h:return list(csv.DictReader(h))
blue='#2866a0'
label(.13,.08,'A',19,True)
fits=json.loads((data/'A_fits.json').read_text())
points=rows('mi_points.csv')
assert len({(r['replicate'],r['n_cells'],r['retention_rate']) for r in points})==len(points)==93
for j,key in enumerate(['cell_number','umi']):
    values=[r for r in rows('mi_summary.csv') if r['curve']==key]
    x,y,sd=np.array([[float(r[k]) for k in ['x','mean','sd']] for r in values]).T
    f=fits[key]
    def curve(n):return f['I_inf']-f['beta']*np.log1p(f['A']/n)
    assert np.isclose(np.sqrt(np.mean((y-curve(x))**2)),f['rmse_means'])
    ax=axes(.95+j*7.25,.22,6.35,2.11)
    gx=np.geomspace(x.min(),x.max(),500)
    ax.plot(gx,curve(gx),color=blue,lw=1.65)
    # Six full-size, full-depth runs contribute to both axes.
    for row,level,mean,spread in zip(values,x,y,sd):
        group=[r for r in points if float(r['n_cells'])==(527450 if j else level)
               and float(r['retention_rate'])==(float(row['retention_rate']) if j else 1.)]
        px=[float(r['median_umi' if j else 'n_cells']) for r in group]
        py=[float(r['mi_nats']) for r in group]
        assert len(group)==int(row['replicates'])
        assert np.allclose([np.mean(px),np.mean(py),np.std(py,ddof=1)],[level,mean,spread])
        ax.scatter(px,py,s=17,color=blue,alpha=.72,edgecolors='white',linewidths=.35,zorder=3)
    ax.set_ylim(-.45,2.7)
    ax.set_ylabel('Information score',fontsize=12)
    ax.set_xlabel(['Training cells','Median training RNA UMI'][j],fontsize=12)
    if j:ax.set_xticks([0,1000,2000,3000,4000],['0','1,000','2,000','3,000','4,000'])
    else:ax.set_xticks([0,125000,250000,375000,500000],['0','125k','250k','375k','500k'])
label(.13,3.10,'B',19,True)
ex=json.loads((data/'example.json').read_text())
for x,key,title in [(.65,'target','Reference'),(7.95,'generated','Generated')]:
    label(x,3.15,title,12,True)
    label(x,3.46,textwrap.fill(ex[key],79,break_on_hyphens=False),11,linespacing=1.38)
label(.13,4.44,'C',19,True)
cmap=LinearSegmentedColormap.from_list('red',['#fffafa','#fdd5c4','#fc9272','#ec5039','#bc1527','#780015'])
def norm(s):return ' '.join(re.sub(r'[^\w\s-]',' ',s.casefold()).split())
short={'CD4-positive, alpha-beta T cell':'CD4+ αβ T cell','CD8-positive, alpha-beta T cell':'CD8+ αβ T cell','naive thymus-derived CD4-positive, alpha-beta T cell':'Naive CD4+ αβ T cell','systemic lupus erythematosus':'SLE','malignant ovarian serous tumor':'Malignant ovarian serous tumor'}
records=rows('confusion.csv')
for i,(task,title) in enumerate(zip(['cell','tissue','disease'],['Cell type','Tissue','Sample disease'])):
    y0=5.18+2.88*i
    label(.65,y0-.31,title,13,True)
    for j,n in enumerate([2220,35520,1600000,12800000]):
        z=[r for r in records if r['task']==task and int(r['n'])==n]
        support=Counter()
        for r in z:support[r['reference']]+=int(r['count'])
        assert sum(support.values())==30000 and len(support)==[160,137,43][i]
        if j==0:
            ref=support;names=[k for k,_ in support.most_common(8)]
            pred=[norm(k) for k in names]
        assert support==ref
        a=np.zeros((8,9))
        for r in z:
            if r['reference'] in names:
                a[names.index(r['reference']),pred.index(r['prediction']) if r['prediction'] in pred else 8]+=int(r['count'])
        assert np.array_equal(a.sum(1),[support[k] for k in names])
        a=a/a.sum(1,keepdims=True)*100
        ax=axes(2.65+2.94*j,y0,2.74,2.27)
        im=ax.imshow(a,vmin=0,vmax=100,cmap=cmap,aspect='auto',interpolation='none')
        if i==0:ax.set_title(f'{n:,} cells',fontsize=12,pad=14,weight='bold')
        ax.set_xticks(range(9),list('12345678')+['Other'],fontsize=8.8)
        ax.set_yticks(range(8))
        if j==0:
            labels=[short.get(k,k[0].upper()+k[1:]) for k in names]
            ax.set_yticklabels([textwrap.fill(f'{m+1}. {v}',26,subsequent_indent='   ') for m,v in enumerate(labels)],fontsize=9.2,linespacing=1)
        else:ax.set_yticklabels([])
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values():spine.set_visible(False)
        for (r,c),v in np.ndenumerate(a):
            if v>=.5:ax.text(c,r,('<1' if v<1 else '>99' if 99.5<=v<100 else f'{v:.0f}'),ha='center',va='center',color='white' if v>=56 else '#301518',size=8.7)
cb=fig.colorbar(im,cax=axes(14.49,5.18,.116,8.03),ticks=[0,25,50,75,100])
cb.ax.set_title('%',size=10);cb.outline.set_visible(False);cb.ax.tick_params(labelsize=8.5,length=2)
for ext in ['pdf','svg','png']:fig.savefig(out/('FigureS20.'+ext),dpi=250)
fig.savefig(out/'FigureS20_review.png',dpi=85)
