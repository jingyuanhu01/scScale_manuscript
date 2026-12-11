from pathlib import Path
import os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/identity_panel_c_mpl')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
H=Path(__file__).resolve().parent;O=H/'panel_c';O.mkdir(exist_ok=True)
c=pd.read_csv(H/'conditions.csv');s=json.loads((H/'SPLIT_MANIFEST.json').read_text());cfg=json.loads((H/'MANIFEST.json').read_text())
p=H/'permanent/seed_0/PRnet_iterative';a=pd.read_csv(p/'acquisitions.csv');b=pd.read_csv(p/'batches.csv');sources=[H/'conditions.csv',H/'SPLIT_MANIFEST.json',H/'MANIFEST.json']
# Verify identical pair-level acquisition order across both models and all seeds.
for seed in range(3):
 for model in ['PRnet','STATE']:
  run=H/'permanent'/f'seed_{seed}'/(model+'_iterative');aa=pd.read_csv(run/'acquisitions.csv');bb=pd.read_csv(run/'batches.csv');done=json.loads((run/'COMPLETE.json').read_text())
  assert done['passed'] and done['added_cells']==500000
  pd.testing.assert_frame_equal(a,aa);pd.testing.assert_frame_equal(b[['round','batch_id','added_cells','cost']],bb[['round','batch_id','added_cells','cost']]);sources += [run/'acquisitions.csv',run/'batches.csv',run/'COMPLETE.json']
assert a.cells.sum()==500000 and b.cost.sum()==496000
prefix=a[a.batch_id.str.startswith('common_prefix_')].copy();assert prefix.cells.sum()==4000
assert prefix.pair_id.tolist()==[e['pair_id'] for e in cfg['common_prefix']]
assert prefix.cells.tolist()==[e['cells'] for e in cfg['common_prefix']]
prefix['added_cells']=prefix.cells.cumsum();prefix['round']=0;prefix['phase']='common warm-up'
online=a[~a.batch_id.str.startswith('common_prefix_')].merge(b[['batch_id','round','added_cells','cost']],on='batch_id',validate='many_to_one');online['phase']='IMS'
assert online.groupby('batch_id').cells.sum().sort_index().equals(b.set_index('batch_id').cost.sort_index())
z=pd.concat([prefix,online],ignore_index=True).merge(c,on='pair_id',validate='many_to_one');assert z.identity_training_allowed.all() and z.eligible.all()
first=z.sort_values('added_cells').drop_duplicates('pair_id');pilot_lines=set(s['pilot_treated_lines']);pilot_drugs=set(s['pilot_treated_drugs']);held_lines=set(s['heldout_lines']);held_drugs=set(s['excluded_drug_aliases'])
assert not set(z.cell_name)&held_lines and not set(z.drug)&held_drugs
shown=c[c.identity_training_allowed].copy()
lines=sorted(shown.cell_name.unique(),key=lambda x:(x not in pilot_lines,x.casefold()));drugs=sorted(shown.drug.unique(),key=lambda x:(x not in pilot_drugs,x.casefold()))
assert len(lines)==34 and len(drugs)==83 and c.eligible.sum()==2545
nl,nd=len(lines),len(drugs)
li={v:i for i,v in enumerate(lines)};di={v:i for i,v in enumerate(drugs)};base=np.zeros((nd,nl));grid=np.full((nd,nl),np.nan)
for r in shown.itertuples():base[di[r.drug],li[r.cell_name]]=2 if r.pilot_cells>0 else 1 if r.eligible else 0
for r in first.itertuples():grid[di[r.drug],li[r.cell_name]]=r.added_cells/1000
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
fig=plt.figure(figsize=(11.2,18.8));ax=fig.add_axes([.37,.17,.57,.78]);palette=['#FFFFFF','#E4E7EA','#DF8278','#DDD4EA']
ax.imshow(base,cmap=ListedColormap(palette),vmin=0,vmax=3,aspect='auto',interpolation='nearest');im=ax.imshow(np.ma.masked_invalid(grid),cmap='viridis',vmin=0,vmax=500,aspect='auto',interpolation='nearest')
ax.set_xticks(range(nl),lines,rotation=90,fontsize=10);ax.set_yticks(range(nd),drugs,fontsize=10);ax.tick_params(length=0,pad=3)
ax.set_xticks(np.arange(-.5,nl,1),minor=True);ax.set_yticks(np.arange(-.5,nd,1),minor=True);ax.grid(which='minor',color='white',lw=.22);ax.tick_params(which='minor',length=0)
for spine in ax.spines.values():spine.set_visible(False)
for pos in [len(pilot_lines)-.5]:ax.axvline(pos,color='#555555',lw=.65)
for pos in [len(pilot_drugs)-.5]:ax.axhline(pos,color='#555555',lw=.65)
early=z[(z.phase=='IMS') & z['round'].between(1,5)].copy()
assert set(early['round'])=={1,2,3,4,5}
for pair,rows in early.groupby('pair_id'):
 r=rows.iloc[0];x,y=li[r.cell_name],di[r.drug]
 ax.add_patch(Rectangle((x-.47,y-.47),.94,.94,fill=False,edgecolor='#FFC857',lw=1,zorder=5))
 label=','.join(str(int(v)) for v in sorted(rows['round'].unique()))
 ax.text(x,y,label,ha='center',va='center',color='white',weight='bold',fontsize=8,zorder=6)
for lo,hi,label in [(0,len(pilot_lines),'Pilot'),(len(pilot_lines),nl,'New cell lines')]:
 color='#C74B43' if label=='Pilot' else '#555555'
 ax.plot([(lo+.1)/nl,(hi-.1)/nl],[1.009,1.009],transform=ax.transAxes,color=color,lw=.65,clip_on=False)
 ax.text((lo+hi)/(2*nl),1.016,label,transform=ax.transAxes,ha='center',va='bottom',fontsize=20,color='#C74B43' if label=='Pilot' else 'black')
for lo,hi,label in [(0,len(pilot_drugs),'Pilot drugs'),(len(pilot_drugs),nd,'New drugs')]:
 color='#C74B43' if label=='Pilot drugs' else '#555555'
 ax.plot([1.009,1.009],[1-(lo+.1)/nd,1-(hi-.1)/nd],transform=ax.transAxes,color=color,lw=.65,clip_on=False)
 ax.text(1.02,1-(lo+hi)/(2*nd),label,transform=ax.transAxes,rotation=90,ha='left',va='center',fontsize=20,color='#C74B43' if label=='Pilot drugs' else 'black')
cax=fig.add_axes([.37,.095,.57,.012]);cb=fig.colorbar(im,cax=cax,orientation='horizontal');cb.set_ticks([0,100,200,300,400,500],labels=['0','100k','200k','300k','400k','500k']);cb.set_label('Added cells at first acquisition',labelpad=8,fontsize=20);cb.ax.tick_params(labelsize=20);cb.outline.set_visible(False)
fig.canvas.draw();renderer=fig.canvas.get_renderer()
for t in [*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]:
 bb=t.get_window_extent(renderer);assert bb.x0>=0 and bb.y0>=0 and bb.x1<=fig.bbox.width and bb.y1<=fig.bbox.height,t.get_text()
for ext in ['png','pdf','svg']:fig.savefig(O/('Figure_C_identity_holdout_500k.'+ext),dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.12)
fig.savefig(O/'preview.png',dpi=110,facecolor='white',bbox_inches='tight',pad_inches=.12);plt.close(fig)
first[['pair_id','cell_name','drug','phase','round','added_cells']].to_csv(O/'first_acquisitions.csv',index=False)
z[['pair_id','cell_name','drug','phase','round','batch_id','cells','added_cells']].to_csv(O/'all_acquisitions.csv',index=False)
audit=dict(source_sha256={str(f.relative_to(H)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},models_and_seeds_identical=True,added_cells=int(a.cells.sum()),warmup_cells=4000,ims_batches=len(b),acquired_combinations=len(first),eligible_pairs=2545,heldout_lines=len(held_lines),heldout_drug_parent_identities=10,heldout_drug_names=len(held_drugs),heldout_acquisitions=0,text_bounds='PASS')
early[['round','batch_id','pair_id','cell_name','drug','cells','added_cells']].to_csv(O/'first_five_batches.csv',index=False)
audit.update(displayed_lines=nl,displayed_drug_names=nd,heldout_area_omitted=True,numbered_batches=[1,2,3,4,5],numbered_combinations=int(early.pair_id.nunique()))
(O/'audit.json').write_text(json.dumps(audit,indent=2))
(O/'caption.txt').write_text('Panel C. First acquisition of each combination under the identity-heldout IMS sequence. Columns: 34 permitted cell lines; rows: 83 permitted source drug names. Held-out rows and columns are omitted from this acquisition map. Within each axis, treated-pilot identities appear first, followed by remaining permitted identities; alphabetical within each group. Color shows cumulative added cells at the completion of the first acquisition block, including the shared 4,000-cell warm-up. Numbers 1–5 mark every combination in the first five IMS batches after the shared warm-up; the warm-up is not numbered. Later revisits are not shown by the color. Salmon: pilot combination not subsequently acquired; gray: eligible but unacquired; white: ineligible for acquisition. Held-out does not mean unavailable for evaluation. Ten drug parent identities correspond to eleven source names because both Tofacitinib aliases are excluded. Acquisition order was verified identical across both models and all three seeds.\n')
print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'}))
