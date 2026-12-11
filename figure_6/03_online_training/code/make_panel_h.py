from pathlib import Path
import os,json,hashlib
os.environ.setdefault('MPLCONFIGDIR','/tmp/identity_h_mpl')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'panel_h';O.mkdir(exist_ok=True)
s=json.loads((H/'SPLIT_MANIFEST.json').read_text());q=pd.read_csv(H/'conditions.csv').sort_values('pair_id');assert np.array_equal(q.pair_id,np.arange(4136))
lines=s['panel_seen_lines']+s['panel_unseen_lines'];drugs=s['panel_seen_drugs']+s['panel_unseen_drugs'];assert len(lines)==len(set(lines))==len(drugs)==len(set(drugs))==20
panel=q[q.cell_name.isin(lines)&q.drug.isin(drugs)].copy();assert len(panel)==400 and panel.evaluation_cells.gt(0).all()
ids=panel.pair_id.to_numpy();rows=[];audits=[];grids=[]
for budget,lo,hi in [(100000,100000,100000),(200000,198000,201000),(500000,500000,500000)]:
 vals=[]
 for seed in range(3):
  root=H/'permanent'/f'seed_{seed}'/'PRnet_iterative';data={}
  for b in sorted(set([lo,hi])):
   p=root/f'means_{b:06d}.npz';receipt=json.loads((root/f'receipt_{b:06d}.json').read_text());sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==receipt['means_sha256'];e=receipt['exposure']
   assert set(lines[:10])<=set(e['seen_lines']) and not set(lines[10:])&set(e['seen_lines']);assert set(drugs[:10])<=set(e['seen_drugs']) and not set(drugs[10:])&set(e['seen_drugs'])
   with np.load(p) as z:
    assert np.array_equal(z['pair_id'],q.pair_id);v=np.sqrt(z['mse'][ids].astype(float));counts=z['reference_n'][ids];assert np.array_equal(counts,panel.evaluation_cells);assert np.isfinite(v).all();data[b]=v
   audits.append(dict(seed=seed,target_budget=budget,saved_budget=b,sha256=sha,seen_unseen_verified=True))
  value=data[lo] if lo==hi else data[lo]+(data[hi]-data[lo])*(budget-lo)/(hi-lo);vals.append(value)
 mean=np.mean(vals,axis=0);sd=np.std(vals,axis=0,ddof=1);grid=np.full((20,20),np.nan)
 for i,r in enumerate(panel.itertuples()):
  row=drugs.index(r.drug);col=lines.index(r.cell_name);grid[row,col]=mean[i]
  rows.append(dict(added_cells=budget,pair_id=r.pair_id,drug=r.drug,cell_line=r.cell_name,row=col,column=row,line_seen=col<10,drug_seen=row<10,reference_cells=int(r.evaluation_cells),raw_cells=int(r.n_cells),rmse_mean=float(mean[i]),rmse_sd=float(sd[i]),lower_budget=lo,upper_budget=hi,**{f'rmse_seed_{seed}':float(vals[seed][i]) for seed in range(3)}))
 assert np.isfinite(grid).all();grids.append(grid)
vmax=float(np.ceil(max(g.max() for g in grids)*20)/20);assert vmax>0
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(13.2,5.4));fig.subplots_adjust(left=.14,right=.86,bottom=.39,top=.85,wspace=.16)
for i,(ax,grid,title) in enumerate(zip(axes,grids,['100k added cells','200k added cells','500k added cells'])):
 im=ax.imshow(grid.T,cmap='Blues',vmin=0,vmax=vmax,aspect='equal',interpolation='nearest');ax.axvline(9.5,color='#D34E4E',lw=.8);ax.axhline(9.5,color='#D34E4E',lw=.8);ax.set_title(title,fontsize=12,pad=28)
 ax.set_xticks(range(20),drugs,rotation=90,ha='center',fontsize=6.5)
 ax.set_yticks(range(20),lines if i==0 else ['']*20,fontsize=7)
 ax.tick_params(length=0,pad=3)
 for x,label in [(.25,'Seen'),(.75,'Unseen')]:ax.text(x,1.025,label,transform=ax.transAxes,ha='center',va='bottom',fontsize=8)
 if i==2:
  ax.text(1.06,.75,'Seen cell lines',transform=ax.transAxes,rotation=90,ha='center',va='center',fontsize=9)
  ax.text(1.06,.25,'Unseen cell lines',transform=ax.transAxes,rotation=90,ha='center',va='center',fontsize=9)
 for sp in ax.spines.values():sp.set_visible(False)
cax=fig.add_axes([.93,.42,.012,.40]);cb=fig.colorbar(im,cax=cax);cb.set_label('RMSE',fontsize=11,labelpad=8);cb.ax.tick_params(labelsize=9,length=2);cb.outline.set_visible(False)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for ax in [*axes,cb.ax]:
 for t in [ax.title,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels(),*ax.texts]:
  if not t.get_visible() or not t.get_text():continue
  bb=t.get_window_extent(renderer);assert bb.x0>=0 and bb.y0>=0 and bb.x1<=fig.bbox.width and bb.y1<=fig.bbox.height,t.get_text()
for ext in ['pdf','svg','png']:fig.savefig(O/f'Figure_H_PRnet_identity_holdout_500k.{ext}',dpi=400,facecolor='white')
fig.savefig(O/'preview.png',dpi=180,facecolor='white');plt.close(fig)
pd.DataFrame(rows).to_csv(O/'plotted_rmse.csv',index=False);pd.DataFrame({'row':range(20),'cell_line':lines,'seen':[True]*10+[False]*10}).to_csv(O/'row_order.csv',index=False);pd.DataFrame({'column':range(20),'drug':drugs,'seen':[True]*10+[False]*10}).to_csv(O/'column_order.csv',index=False)
(O/'audit.json').write_text(json.dumps(dict(model='PRnet',method='IMS',orientation='Rows: cell lines; columns: drugs',seeds=[0,1,2],budgets=[100000,200000,500000],shared_color_limits=[0,vmax],clipped_values=0,panel_selection='Fixed pretraining-run manifest, independent of model errors; same rows and columns at all budgets',seen_definition='Present in pilot OR online training by evaluated budget, including pilot control exposure. Checked at both brackets.',pretraining='Adaptation holdout only; evaluation control-conditioned, no claim of never seen in model pretraining.',reference_counts_range=[int(panel.evaluation_cells.min()),int(panel.evaluation_cells.max())],low_count_raw_pairs=int((panel.n_cells<750).sum()),interpolation='200k per-pair RMSE interpolated between 198k and 201k; measured references unchanged, no imputation of reference data.',aggregation='Arithmetic mean of per-pair RMSE over three seeds',sources=audits),indent=2))
(O/'caption.txt').write_text('Panel H. PRnet–IMS mean per-combination RMSE across three seeds at 100k, 200k and 500k added cells. Rows: cell lines; columns: drugs. Fixed randomly selected 20×20 panel: 10 adaptation-seen and 10 adaptation-heldout identities on each axis, with the same order throughout. Seen includes pilot or online training, including control exposure; unseen does not imply absence from upstream pretraining. All 400 tiles have measured references, including low-cell-count combinations. Shared linear color scale without clipping. 200k uses linear interpolation of per-pair RMSE between saved complete batches at 198k and 201k; 100k and 500k are exact checkpoints. This interpolates performance, not reference expression. Three-seed mean of RMSE, not RMSE of ensemble predictions. Seeds 0–1 CPU; seed 2 GPU.\n');print('DONE',vmax,flush=True)
