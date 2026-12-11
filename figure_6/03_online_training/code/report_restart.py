from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;R=Path('/n/netscratch/rongma_lab/Lab/jingyuan')/H.name;O=H/'results';O.mkdir(exist_ok=True)
assert json.loads((H/'INPUT_ARCHIVE_COMPLETE.json').read_text())['passed']
c=json.loads((H/'MANIFEST.json').read_text());split=json.loads((H/'SPLIT_MANIFEST.json').read_text());q=pd.read_csv(H/'conditions.csv');methods=c['methods'];labels={'random':'Random','iterative':'IMS','badge':'BADGE','iterpert_fixed':'Frozen ITERPERT'};colors=dict(zip(methods,['#777777','#246C9B','#CF8E25','#6D5492']));grid=np.arange(0,500001,1000);tables=[];lines=[];endpoints=[]
def derivative(x,y):
 ans=[]
 for t in grid:
  d=(x-t)/50000;sel=abs(d)<1
  if sel.sum()<5:ans.append(np.nan);continue
  xx=(x[sel]-t)/1000;w=(1-abs(d[sel])**3)**3;X=np.c_[np.ones(len(xx)),xx,xx*xx];coef=np.linalg.lstsq(X*np.sqrt(w[:,None]),y[sel]*np.sqrt(w),rcond=None)[0];ans.append(coef[1])
 return np.array(ans)
for seed in c['seeds']:
 for model in c['models']:
  for method in methods:
   run=R/'runs'/f'seed_{seed}'/(model+'_'+method);done=json.loads((run/'COMPLETE.json').read_text());assert done['passed'] and done['added_cells']==500000 and done['updates']==40000
   assert len(done['exposure']['heldout_lines_still_unseen'])>=10 and len(done['exposure']['heldout_drugs_still_unseen'])>=10
   # Recompute subgroup labels from actual counts and pilot control exposure; this also normalizes an initial label-only startup patch.
   records=[]
   for saved in sorted(run.glob('means_*.npz')):
    budget=int(saved.stem.split('_')[-1]);zz=np.load(saved);cnt=zz['treated_pair_counts'];ls_seen=np.bincount(q.line_index,weights=cnt,minlength=44)>0;ds_seen=np.bincount(q.drug_index,weights=cnt,minlength=94)>0
    if model=='PRnet':ls_seen[q.loc[q.cell_name.isin(split['pilot_PRnet_control_lines']),'line_index'].unique()]=True
    li=q.line_index.to_numpy();di=q.drug_index.to_numpy();groups={'all':np.ones(4136,bool),'seen_seen':ls_seen[li]&ds_seen[di],'unseen_line':~ls_seen[li]&ds_seen[di],'unseen_drug':ls_seen[li]&~ds_seen[di],'unseen_both':~ls_seen[li]&~ds_seen[di]}
    for group,mask in groups.items():
     if mask.any():records.append({'added_cells':budget,'group':group,'pairs':int(mask.sum()),'valid_information_pairs':int(np.isfinite(zz['information'][mask]).sum()),'information_nats':float(np.nanmean(zz['information'][mask])),'rmse':float(np.sqrt(zz['mse'][mask].mean())),'signed_pearson':float(np.nanmean(zz['rho'][mask])),'deg_precision50':float(zz['deg_precision50'][mask].mean()),'top50_overlap':float(zz['top50_overlap'][mask].mean())})
   f=pd.DataFrame(records);f.to_csv(run/'curves_exposure_audited.csv',index=False);f.to_csv(H/'permanent'/f'seed_{seed}'/(model+'_'+method)/'curves_exposure_audited.csv',index=False);f['seed']=seed;f['model']=model;f['method']=method;tables.append(f);a=f[f.group=='all'].sort_values('added_cells');x=a.added_cells.to_numpy();vals={metric:np.interp(grid,x,a[metric]) for metric in ['information_nats','rmse','deg_precision50']};vals['information_derivative']=derivative(x,a.information_nats.to_numpy())
   z=pd.DataFrame({'added_cells':grid,**vals});z['seed']=seed;z['model']=model;z['method']=method;lines.append(z)
   p=H/'permanent'/f'seed_{seed}'/(model+'_'+method)/'means_500000.npz';z=np.load(p);assert np.array_equal(z['pair_id'],np.arange(4136));e=pd.DataFrame({'pair_id':z['pair_id'],'information':z['information'],'rmse':np.sqrt(z['mse']),'deg_precision50':z['deg_precision50']});e['seed']=seed;e['model']=model;e['method']=method;endpoints.append(e)
curves=pd.concat(tables);curves.to_csv(O/'curves_all.csv',index=False);s=pd.concat(lines);s.to_csv(O/'smoothed_curve_grid.csv',index=False);end=pd.concat(endpoints);end.to_csv(O/'endpoint_pair_metrics.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(2,4,figsize=(17,8),layout='constrained')
for i,model in enumerate(c['models']):
 for j,(metric,title) in enumerate([('information_nats','Absolute information proxy (nats)'),('information_derivative','Smoothed derivative (nats / 1k cells)'),('rmse','Mean-expression RMSE'),('deg_precision50','DEG precision@50')]):
  ax=axs[i,j]
  for method in methods:
   z=s[(s.model==model)&(s.method==method)].groupby('added_cells')[metric].agg(['mean','std']);x=z.index.to_numpy()/1000;ax.plot(x,z['mean'],color=colors[method],label=labels[method]);ax.fill_between(x,z['mean']-z['std'],z['mean']+z['std'],color=colors[method],alpha=.13)
  ax.set(title=model+' | '+title,xlabel='Added treated cells (thousands)');ax.grid(alpha=.15)
  if i==0 and j==0:ax.legend(frameon=False)
fig.suptitle('Identity-heldout500k benchmark | mean ± sample SD over3conditional seeds\nSeeds0–1 CPU; seed2 GPU. No heldout identity enters adaptation.',fontsize=14)
for ext in ['png','pdf']:fig.savefig(O/('curves.'+ext),dpi=170,bbox_inches='tight')
plt.close(fig)
ls=split['panel_seen_lines']+split['panel_unseen_lines'];ds=split['panel_seen_drugs']+split['panel_unseen_drugs'];panel=q[q.cell_name.isin(ls)&q.drug.isin(ds)][['pair_id','cell_name','drug']]
for metric in ['information','rmse','deg_precision50']:
 z=end.groupby(['model','method','pair_id'])[metric].mean().reset_index().merge(panel,on='pair_id');vmax=1 if metric=='deg_precision50' else float(z[metric].max());fig,axs=plt.subplots(2,4,figsize=(20,11),layout='constrained')
 for i,model in enumerate(c['models']):
  for j,method in enumerate(methods):
   ax=axs[i,j];v=z[(z.model==model)&(z.method==method)].pivot(index='cell_name',columns='drug',values=metric).reindex(index=ls,columns=ds);im=ax.imshow(v.to_numpy(),vmin=0,vmax=vmax,cmap='viridis',aspect='auto');ax.axhline(9.5,color='white',lw=1);ax.axvline(9.5,color='white',lw=1);ax.set_title(model+' | '+labels[method]);ax.set_yticks(range(20),ls if j==0 else ['']*20,fontsize=7);ax.set_xticks(range(20),ds if i==1 else ['']*20,rotation=65,ha='right',fontsize=6)
 fig.colorbar(im,ax=axs.ravel().tolist(),fraction=.015,pad=.01,label=metric);fig.suptitle('500k added cells | '+metric+' | shared scale across models and methods\nFirst10 identities: treated-seen; last10: adaptation-heldout | mean of3seeds',fontsize=14)
 for ext in ['png','pdf']:fig.savefig(O/(f'heatmap_500k_{metric}.'+ext),dpi=180,bbox_inches='tight')
 plt.close(fig)
panel.merge(q[['pair_id','n_cells','evaluation_cells']],on='pair_id').to_csv(O/'heatmap_reference_counts.csv',index=False)
(H/'COMPARISON_COMPLETE.json').write_text(json.dumps({'passed':True,'runs':24,'models':c['models'],'methods':methods,'seeds':c['seeds'],'added_cells':500000,'treated_pilot_cells':153338,'heldout_lines':split['heldout_lines'],'heldout_drugs':split['heldout_drugs'],'backend_caveat':'Seeds0–1CPU,seed2GPU; compare methods within seed and report backend contribution to replicate variation','result_files':sorted(p.name for p in O.iterdir())},indent=2));print('COMPARISON COMPLETE',flush=True)
