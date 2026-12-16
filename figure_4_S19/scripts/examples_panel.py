from pathlib import Path
import json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,Circle,Polygon, FancyArrowPatch
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
D=Path(__file__).resolve().parents[1]/'data'
ink='#172b3d';mute='#415e73';blue='#2468ab';teal='#00786f';violet='#99478f'
def t(x,y,s,f=12,c=ink,b=False,h='center'):
 ax.text(x,y,s,ha=h,va='center',fontsize=f,color=c,weight='bold' if b else 'normal')
def box(x,y,w,h,fill,edge,r=9,lw=1.1):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fill,ec=edge,lw=lw))
def arrow(x,y,u,v,c=ink,dash=False):
 ax.plot([x,u-(7 if u>x else 0)],[y,v-(7 if v>y else 0)],color=c,lw=1.65,ls=(0,(3,2)) if dash else '-')
 ax.add_patch(Polygon([(u,v),(u-9,v-4),(u-9,v+4)] if u>x else [(u,v),(u-4,v-9),(u+4,v-9)],fc=c))
rng=np.random.default_rng(31)
def heat(x,y,n,m,w,h,colors):
 for j in range(m):
  for k in range(n):
   ax.add_patch(Rectangle((x+k*w,y+j*h),w,h,fc=colors[rng.integers(len(colors))],ec='white',lw=.85))

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
levels=['Reference','2,220','35,520','12.8M']
green='#007461';red='#b63d24';line='#d5e1e8';pale='#edf4fa'
def label(x,y,s,f=12,c=ink,b=False):t(x,y,s,f,c,b,'left')
def rule(x,y,w):ax.plot([x,x+w],[y,y],color=line,lw=.8)
def key(x,y):
 label(x,y,'Match',10.8,green,True);label(x+75,y,'Mismatch',10.8,red,True)
def value(x,y,v,g,ref=False,f=11.5):
 color=ink if ref else green if v==g else red
 if not ref:label(x,y,'✓' if v==g else '×',f+1,color,True)
 label(x+14,y,v,f,color,ref)
def grid(x,y,a,j):
 box(x,y,574,28,pale,'none',4)
 for dx,s in zip([9,131,265,396],['Pretraining cells','Cell type','Tissue','Sample disease']):label(x+dx,y+14,s,10.5,mute,True)
 for r,row in enumerate(a):
  cy=y+44+r*27
  label(x+9,cy,levels[r],11,ink,r==0)
  for k,dx in enumerate([117,251,382]):value(x+dx,cy,row[k],a[0][k],r==0,9.9 if len(row[k])>23 else 11)
  rule(x,cy+13,574)
cases=json.loads((D/'examples.json').read_text())
fig=plt.figure(figsize=(600/72,365/72))
ax=fig.add_axes([0,0,1,1],frameon=False);ax.set(xlim=(0,600),ylim=(365,0));ax.axis('off')
label(13,17,'Predicted annotations',16,ink,True)
label(13,39,'scGPT + Mistral   ·   Seed 0   ·   Two selected test cells',11,mute)
key(415,39)
for j,case in enumerate(cases):grid(13,54+j*155,case,j)
for ext in ['svg','pdf','png']:fig.savefig('Figure4B.'+ext,dpi=300)
fig.savefig('Figure4B_view.png',dpi=98)
