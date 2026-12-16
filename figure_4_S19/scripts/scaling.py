import os
inputs=os.environ.get('FIG4_TABLES','data')
assert inputs in ('data','refit')
from pathlib import Path
import sys,csv,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
out=Path(__file__).resolve().parents[1]/'final'
def read(f):
 with open(out.parent/inputs/(Path(f).name+'.csv')) as h:return list(csv.DictReader(h))
scores=read('panelC_text12/scores')
curves=read('panelC_text12/scScale_curves')
acc=read('accuracy_ceiling/accuracy')
pars={(r['pair'],r['metric']):r for r in read('accuracy_ceiling/ceilings')}
fg={(r['encoder'],r['generator']):r for r in read('panelFG/panelFG')}
enc=['scGPT','Geneformer','scVI']
models=['mistral','qwen','gpt-oss','llama2','phi']
names=['Mistral','Qwen','GPT-OSS','Llama','Phi']
colors=['#326fc0','#dc8a1d','#228770','#a05497','#d34e39']
mpl.rcParams.update({'font.size':10.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':14,'axes.labelsize':12})
def axis(fig,x,y,w,h,title,grid='y'):
 W,H=fig.get_size_inches()
 a=fig.add_axes([x/W,y/H,w/W,h/H])
 a.set_title(title,pad=9)
 a.set_axisbelow(True)
 a.grid(axis=grid,lw=.7,color='#dfe3e7')
 return a
def trend(a,j,D):
 e=enc[j] if D else 'scGPT'
 key='I_nats' if D else ['cell_balanced','tissue_balanced','disease_balanced'][j]
 for m,c in zip(models,colors):
  pair=m+'-'+e.lower()
  u,v=np.array([(float(r['n']),float(r[key])) for r in (scores if D else acc) if r['pair']==pair]).T
  assert len(u)==42
  if D:x,y=np.array([(float(r['n']),float(r['I_fitted'])) for r in curves if r['pair']==pair]).T
  else:
   p=pars[pair,key];x=np.geomspace(2220,12800000,501)
   y=float(p['ceiling_pct'])-float(p['C'])*np.log1p(float(p['B'])/x)
  a.plot(x,y,lw=2,color=c)
  a.scatter(u,v,s=13,color=c,alpha=.75,edgecolors='white',lw=.35,zorder=3)
 a.set_xscale('log')
 a.set_xlim(1200,25000000)
 a.set_xticks([2220,1e4,1e5,1e6,12800000],['2.22k','10k','100k','1M','12.8M'],fontsize=9.5)
 a.xaxis.set_minor_locator(NullLocator())
 a.set_xlabel('Pretraining cells' if D else 'scGPT pretraining cells')
 if D:
  a.set(ylim=(2.19,7.76),yticks=range(3,8))
  if j:a.tick_params(labelleft=False)
  else:a.set_ylabel('Information score')
 else:
  h=[30,14,18][j];a.set(ylim=(0,h),yticks=range(0,h+1,[5,2,3][j]))
  if j==0:a.set_ylabel('Balanced accuracy (%)')
  b=100/[160,137,43][j]
  a.axhline(b,color='black',lw=1.1,ls=(0,(5,3)))
  a.annotate('Random guess '+['0.63%','0.73%','2.33%'][j],(.98,b),xycoords=a.get_yaxis_transform(),xytext=(0,3),textcoords='offset points',ha='right',fontsize=9,bbox=dict(fc='white',ec='none',pad=.3))
def row(fig,D,y):
 for j,title in enumerate(enc if D else ['Cell type','Tissue','Sample disease']):
  a=axis(fig,.64+3.32*j,y+(.94 if D else .62),2.98,1.86 if D else 2.48,title)
  trend(a,j,D)
 if D:
  W,H=fig.get_size_inches()
  fig.legend([Line2D([],[],lw=3,color=c) for c in colors],names,ncol=5,loc='center',bbox_to_anchor=(5.35/W,(y+.22)/H),frameon=False,fontsize=12)
def summary(fig,F,x,y):
 a=axis(fig,x+(.52 if F else 1.04),y+(.94 if F else .62),3.84 if F else 3.22,1.86 if F else 2.48,'Information ceiling' if F else 'Cells to 95% of ceiling','y' if F else 'x')
 for j,(name,c) in enumerate(zip(names,colors)):
  pos=np.arange(3)+(j-2)*.168
  v=np.array([float(fg[e,name]['I_infinity_nats' if F else 'n95_cells']) for e in enc])
  if F:
   a.bar(pos,v,width=.15,color=c)
   for i,t in zip(pos,v):a.text(i,t+.09,f'{t:.2f}',rotation=90,ha='center',va='bottom',fontsize=8)
  else:
   a.barh(pos,v-40000,left=40000,height=.15,color=c)
   for i,t in zip(pos,v):a.text(t*1.055,i,f'{t/1e6:.2f}M' if t>=1e6 else f'{t/1e3:.0f}k',va='center',fontsize=8.5)
 if F:
  a.set(xticks=range(3),xticklabels=enc,ylim=(0,9.4),yticks=range(0,9,2),ylabel=r'$I_\infty$',xlabel='Cell encoder')
 else:
  a.set_xscale('log');a.set(xlim=(40000,4800000),ylim=(2.5,-.5),yticks=range(3),yticklabels=enc,xlabel='Pretraining cells (log scale)')
  a.set_xticks([5e4,1e5,5e5,1e6,3e6],['50k','100k','500k','1M','3M'])
  a.xaxis.set_minor_locator(NullLocator())
def save(fig,name):
 for fmt in ['svg','pdf','png']:fig.savefig(out/(name+'.'+fmt),dpi=300)
 fig.savefig(out/(name+'_review.png'),dpi=90)
 plt.close(fig)
for k in 'DEFG':
 h=3.24 if k in 'DF' else 3.55
 fig=plt.figure(figsize=(10.5 if k in 'DE' else 4.5,h))
 if k in 'DE':row(fig,k=='D',0)
 else:summary(fig,k=='F',0,0)
 save(fig,'Figure4'+k)
fig=plt.figure(figsize=(15,6.79))
row(fig,True,3.55);row(fig,False,0)
summary(fig,True,10.5,3.55);summary(fig,False,10.5,0)
save(fig,'Figure4DEFG')

for j,title in enumerate(['Cell type','Tissue','Sample disease']):
 fig=plt.figure(figsize=(4.34,3.55))
 a=axis(fig,.71,.62,3.42,2.48,title)
 trend(a,j,False)
 a.set_ylabel('Balanced accuracy (%)')
 save(fig,'E_'+['cell','tissue','disease'][j])
