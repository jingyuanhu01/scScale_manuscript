"""Shared rendering settings for final T-cell figures."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent.parent
FRACTIONS=(.15,.5,.8,1.)
SEED=20260819
TYPES=('TN','TCM','TEM','TEMRA','nTreg')
TIMES=('0h','16h','40h','5d')
COLORS=dict(zip(TYPES,[['#9ECAE1','#6BAED6','#3182BD','#08519C'],['#A1D99B','#74C476','#31A354','#006D2C'],['#FDBE85','#FD8D3C','#E6550D','#A63603'],['#CBC9E2','#9E9AC8','#756BB1','#54278F'],['#FBB4B9','#F768A1','#C51B8A','#7A0177']]))
PALETTE={1:'#2563eb',2:'#7c3aed',3:'#d4a72c',4:'#0891b2'}
MODULE_NAMES={1:'Cytotoxic effector',2:'Activation / differentiation',3:'CCR7 / interferon',4:'Growth / metabolism'}
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'font.size':9})
def read(stage,name):return pd.read_csv(ROOT/'data'/(stage+'_'+name))
def clean(ax):
 ax.set_xticks([]);ax.set_yticks([])
 for sp in ax.spines.values():sp.set_visible(False)
def limits(frames,x='umap_1',y='umap_2'):
 a=pd.concat(frames)[[x,y]].to_numpy();lo,hi=np.quantile(a,[.002,.998],axis=0);pad=.06*np.maximum(hi-lo,1e-6)
 return lo[0]-pad[0],hi[0]+pad[0],lo[1]-pad[1],hi[1]+pad[1]
def umap(ax,t,lim,size=2):
 t=t[t.Cell_type.isin(TYPES)];order=np.random.default_rng(SEED).permutation(len(t));u=t[['umap_1','umap_2']].to_numpy();c=[COLORS[a][TIMES.index(b)] for a,b in zip(t.Cell_type,t.Time_point)]
 ax.scatter(u[order,0],u[order,1],c=np.array(c)[order],s=size,lw=0,rasterized=True);ax.set_xlim(lim[:2]);ax.set_ylim(lim[2:]);clean(ax)
def cell_legend(ax,fontsize=7):
 ax.axis('off')
 for k,t in enumerate(TIMES):ax.text(.08+k*.18,.95,t,ha='center',fontsize=fontsize,transform=ax.transAxes)
 for i,label in enumerate(TYPES):
  for k in range(4):ax.scatter(.08+k*.18,.80-i*.15,s=15,color=COLORS[label][k],transform=ax.transAxes)
  ax.text(.8,.80-i*.15,label,va='center',fontsize=fontsize,transform=ax.transAxes)
def network(ax,nodes,edges,size=12,opacity_cutoff=None):
 xy=nodes.set_index('gene')[['network_x','network_y']]
 for positive,color,width,alpha in [(True,'#2e8b57',.55,.22),(False,'#d1495b',.65,.35)]:
  e=edges[(edges.correlation>=0)==positive]
  segments=np.stack([xy.loc[e.source_gene].to_numpy(),xy.loc[e.target_gene].to_numpy()],axis=1) if len(e) else []
  if opacity_cutoff is not None and len(e):
   # One absolute-correlation mapping, shared by every depth and both signs.
   alpha=.15+.70*np.clip((e.correlation.abs().to_numpy()-opacity_cutoff)/(1-opacity_cutoff),0,1)
  ax.add_collection(LineCollection(segments,colors=color,linewidths=width,alpha=alpha))
 for module in sorted(PALETTE):
  p=nodes[nodes.module==module];ax.scatter(p.network_x,p.network_y,s=size,color=PALETTE[module],edgecolor='white',lw=.25,alpha=.94,zorder=3)
 a=xy.to_numpy();pad=.06*np.ptp(a,axis=0);ax.set_xlim(a[:,0].min()-pad[0],a[:,0].max()+pad[0]);ax.set_ylim(a[:,1].min()-pad[1],a[:,1].max()+pad[1]);ax.set_aspect('equal');clean(ax)
def network_legend(ax,fontsize=7):
 ax.axis('off');handles=[Line2D([],[],marker='o',lw=0,color=PALETTE[k],label=v,markersize=4) for k,v in MODULE_NAMES.items()]
 handles += [Line2D([],[],color='#2e8b57',label='Positive correlation'),Line2D([],[],color='#d1495b',label='Negative correlation')]
 ax.legend(handles=handles,frameon=False,loc='center left',fontsize=fontsize,handlelength=1.8)
def save(fig,out,stem,png=False):
 out.mkdir(parents=True,exist_ok=True);fig.savefig(out/(stem+'.pdf'),dpi=240,facecolor='white',bbox_inches='tight')
 if png:fig.savefig(out/(stem+'.png'),dpi=180,facecolor='white',bbox_inches='tight')
 plt.close(fig)
