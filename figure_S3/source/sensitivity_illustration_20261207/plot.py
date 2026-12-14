from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':12,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(6.5,3.9))
n=np.linspace(100,950,600);Iinf=10;N1,N2=200,400
colors=['#2874a6','#d95f02']
for K,col,lab in [(200,colors[0],'Lower sensitivity (smaller $K$)'),(600,colors[1],'Higher sensitivity (larger $K$)')]:
 y=Iinf-K/n
 ax.plot(n,y,color=col,lw=2,label=lab)
 y1,y2=Iinf-K/N1,Iinf-K/N2
 ax.plot([N1,N2],[y1,y2],'o',color=col,ms=5,zorder=4)
 ax.plot([N1,N2],[y1,y1],ls=':',lw=1,color=col,alpha=.75)
 ax.annotate('',xy=(N2,y2),xytext=(N2,y1),arrowprops=dict(arrowstyle='<->',color=col,lw=1.4,shrinkA=1,shrinkB=1))
 ax.text(N2+22,(y1+y2)/2,rf'$\Delta I={y2-y1:g}$',color=col,va='center',fontsize=10)
ax.axhline(Iinf,color='#555',ls='--',lw=1)
ax.text(936,Iinf+.05,r'$I_\infty^n$',ha='right',va='bottom',color='#555')
for N in (N1,N2):ax.axvline(N,ls=':',color='#aaa',lw=.85,zorder=0)
ax.set(xlim=(95,955),ylim=(3.8,10.45),xlabel='Cell number $n$',ylabel='Information score $I(n)$',title=r'Cell-number sensitivity: $I(n)\approx I_\infty^n-K/n$')
ax.legend(loc='lower right',frameon=False,fontsize=10)
ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(P/f'cell_number_sensitivity_illustration.{ext}',dpi=240,bbox_inches='tight')
