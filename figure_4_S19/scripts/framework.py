from pathlib import Path
import json,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,Circle,Polygon, FancyArrowPatch
from matplotlib.textpath import TextToPath
from matplotlib.font_manager import FontProperties
mpl.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
s='The annotated cell type is B cell, the annotated tissue is blood, and the sample disease annotation is normal.'
ink='#172b3d';mute='#415e73';blue='#2468ab';teal='#00786f';violet='#99478f'
fig=plt.figure(figsize=(600/72,490/72));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,600),ylim=(490,0));ax.axis("off")
def t(x,y,s,f=12,c=ink,b=False,h='center'):
 ax.text(x,y,s,ha=h,va='center',fontsize=f,color=c,weight='bold' if b else 'normal')
def box(x,y,w,h,fill,edge,r=9,lw=1.1):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=fill,ec=edge,lw=lw))
def arrow(x,y,u,v,c=ink,dash=False):
 ax.plot([x,u-(7 if u>x else 0)],[y,v-(7 if v>y else 0)],color=c,lw=1.65,ls=(0,(3,2)) if dash else '-')
 ax.add_patch(Polygon([(u,v),(u-9,v-4),(u-9,v+4)] if u>x else [(u,v),(u-4,v-9),(u+4,v-9)],fc=c))
t(10,19,'A',22,ink,True,'left');t(47,19,'Cell-to-text framework',16,ink,True,'left')
rng=np.random.default_rng(31)
def heat(x,y,n,m,w,h,colors):
 for j in range(m):
  for k in range(n):
   ax.add_patch(Rectangle((x+k*w,y+j*h),w,h,fc=colors[rng.integers(len(colors))],ec='white',lw=.85))
t(132,62,'Pretraining data',15,ink,True)
heat(47,82,12,6,14,12,['#fae9e0','#f7d9c8','#edb496','#dc8351','#f3cab3'])
t(132,177,'2.2k–12.8M cells',13,mute)
arrow(234,119,339,119)
t(444,62,'Single-cell foundation model',15,ink,True)
cols=[[(364,y) for y in (92,119,146)],[(444,y) for y in (82,107,132,157)],[(524,y) for y in (101,137)]]
for l,r in zip(cols,cols[1:]):
 for a in l:
  for b in r:ax.plot(*zip(a,b),color='#4886a4',lw=1.1,zorder=1)
for k,col in enumerate(cols):
 for a in col:ax.add_patch(Circle(a,8.1,fc=['#d7eef8','#a1d5ed','#69b2da'][k],ec='#164866',lw=1.65,zorder=2))
t(444,183,'Geneformer   ·   scGPT   ·   scVI',13,ink)
arrow(444,199,444,279)
t(134,227,'Paired cells and descriptions',14,ink,True)
for j,(cell,tissue,dis) in enumerate([('B cell','blood','COVID-19'),('T cell','liver','normal'),('Macrophage','lung','COVID-19')]):
 y=262+40*j
 heat(16,y-11,5,1,12,22,['#efddec','#dcb5d7','#aa63a1','#cb91bf','#954e91'])
 ax.plot([81,97],[y,y],color='#97618f',lw=1.3)
 t(105,y-7,cell,12,violet,True,'left')
 t(105,y+8,tissue+'  ·  '+dis,11.6,mute,False,'left')
arrow(266,240,441,240,teal,True)
t(348,226,'Cell-to-text training',12,teal,True)
ax.add_patch(Circle((444,240),3.5,fc=teal))
icons=plt.imread(Path(__file__).resolve().parents[1]/'data/panelA_icons.png')
box(298,283,292,89,icons[0,0], '#b6a5bc',9,1)
t(444,300,'Language model',15,ink,True)
ax.imshow(icons,extent=(319,569,344,308.74),aspect='auto',zorder=2,interpolation='lanczos')
for x,name in zip([342,393,446,497,550],['Mistral','Qwen','GPT-OSS','Llama','Phi']):t(x,357,name,10.2,ink)
arrow(444,373,444,399)
box(11,402,579,78,'#f1f6fa','#cddfe9',8)
t(26,419,'Generated description',14,ink,True,'left')
t(573,419,'scGPT (12.8M) + Mistral',11.5,mute,False,'right')
lines=[['The annotated cell type is ','B cell',', the annotated tissue is ','blood',','],['and the sample disease annotation is ','normal','.']]
assert ' '.join(map(''.join,lines))==s
for j,line in enumerate(lines):
 x=26
 for l,part in enumerate(line):
  emph=l%2==1;f=14
  t(x,443+21*j,part,f,([violet,blue][l//2] if j==0 else teal) if emph else ink,emph,'left')
  x+=TextToPath().get_text_width_height_descent(part,FontProperties(size=f,weight='bold' if emph else 'normal'),False)[0]
 assert x<585
for ext in ['png','pdf','svg']:fig.savefig('Figure4A.'+ext,dpi=300)
fig.savefig('review_v2.png',dpi=121)
