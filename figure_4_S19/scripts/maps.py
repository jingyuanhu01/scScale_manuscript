from pathlib import Path
import json,numpy as np,csv,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Wedge
from collections import Counter
z=np.load(Path(__file__).resolve().parents[1]/'data/maps.npz')
xy=z['xy'];inv=z['inv'];code=z['code'];i=int(z['i'])
assert len(code)==10000 and inv.shape==(3,10000)
ink='#000000';sub='#456074'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':ink})
palette=['#2972bd','#da4d46','#15996e','#ae54ac','#e59014','#645ac6','#12abb9','#a2693e','#bcc4cd']
families=['Neurons / glia','T cells','Myeloid','B / plasma cells','Epithelial','NK / innate lymphoid','Endothelial','Stromal / muscle','Other specified']
def limits(A):
 c=(A.min(0)+A.max(0))/2;rad=np.ptp(A,axis=0).max()*.55
 return c,rad
names=families
mpl.rcParams['svg.fonttype']='none'
H=15.67
fig=plt.figure(figsize=(8.5,H))
def txt(x,y,t,size=11,b=False,c=ink):
 fig.text(x,1-y/H,t,size=size*1.7,weight='bold' if b else 'normal',color=c,ha='center',va='center')
for k,n in enumerate(['4,440','12.8M']):
 x=.255+.49*k
 txt(x,.52,n+chr(10)+'pretraining cells',16,True)
for j,t in enumerate(['scGPT cell embedding','Generated text descriptions','Reference text descriptions']):
 y=[1.36,5.75,10.14][j]
 txt(.5,y,t,14,True)
 for k in range(2):
   x=.255+.49*k
   side=3.81
   top=y+.22
   a=fig.add_axes([x-side/17,1-(top+side)/H,side/8.5,side/H])
   a.axis('off');a.set_aspect('equal')
   if j==0:
    A=z[['low','high'][k]];mark=A[i]
    order=np.random.default_rng(42).permutation(len(A));order=order[np.argsort(code[order]!=8,kind='stable')]
    a.scatter(*A[order].T,c=np.array(palette)[code[order]],s=4,alpha=.78,lw=0,rasterized=True)
   else:
    ix=inv[k if j==1 else 2];A=xy;mark=A[ix[i]]
    counts=np.zeros((len(A),9),int);np.add.at(counts,(ix,code),1)
    total=counts.sum(1)
    scale=limits(A)[1]/136
    for q in np.argsort(-total):
     if total[q]==0:break
     theta=0
     for l in np.flatnonzero(counts[q]):
      end=theta+360*counts[q,l]/total[q]
      a.add_patch(Wedge(A[q],scale*(1.3+.84*np.sqrt(total[q])),theta,end,facecolor=palette[l],edgecolor='none',alpha=.91))
      theta=end
   c,r=limits(A);a.set_xlim(c[0]-r,c[0]+r);a.set_ylim(c[1]-r,c[1]+r)
   a.scatter(*mark,marker='*',s=510,facecolors='black',edgecolors='white',lw=1.35,zorder=10,clip_on=False)
handles=[Line2D([],[],ls='',marker='o',ms=12,mec='none',color=p) for p in palette]
fig.legend(handles,names,loc='lower center',bbox_to_anchor=(.5,.04/H),ncol=3,frameon=False, fontsize=17.51,handlelength=.85,columnspacing=.7,handletextpad=.25)
for ext in ['pdf','svg','png']:fig.savefig('Figure4C.'+ext,dpi=320)
fig.savefig('Figure4C_review.png',dpi=80)
