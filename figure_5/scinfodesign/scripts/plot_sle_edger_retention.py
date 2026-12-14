#!/usr/bin/env python3
"""Audited detection retention maps; display rows fixed before shallow fits."""
from __future__ import annotations
import argparse
import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import matplotlib.patheffects as path_effects
from scipy.stats import false_discovery_control
from prepare_sle_edger_retention import OUT, MODULES, dump
from run_sle_step9_one_time_validation import CELL_TYPES_S3, sha256

COLORS={'Up-Pan':'#4867AA','Up-Monocyte':'#E07B39','Up-T':'#55A868','Up-B':'#B279A2',
        'Down-Pan':'#6B7785','Down-Monocyte':'#D4A72C','Unassigned':'#999999'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})

def read_run(out,run):
    return pd.concat([pd.read_csv(out/'statistics'/f'{run}__{ct}__{anc}.csv.gz')
                      for ct in CELL_TYPES_S3 for anc in ['Asian','European']],ignore_index=True)

def compare(ref,result):
    base=ref[['reference_id','gene','module','raw_index','cell_type','ancestry','logFC','FDR','original_paper_logFC']].rename(
        columns={'logFC':'full_logFC','FDR':'full_FDR'})
    frame=base.merge(result,on=['raw_index','cell_type','ancestry'],how='left',validate='many_to_one')
    assert len(frame)==len(ref) and frame.status.notna().all()
    frame['estimable']=frame.status.eq('estimable')&np.isfinite(frame.logFC)
    frame['same_direction']=frame.estimable & (np.sign(frame.logFC)==np.sign(frame.full_logFC))
    frame['retained']=frame.same_direction & frame.is_DE.astype(bool)
    frame['retention_status']=np.select([
        ~frame.estimable,frame.retained,frame.estimable&~frame.same_direction,
        (frame.FDR>=.05)&(frame.logFC.abs()<=.5),frame.FDR>=.05],
        ['not_estimable','retained','direction_reversed','FDR_and_effect_cutoff','FDR_cutoff'],default='effect_cutoff')
    return frame

def metrics(frame):
    ok=frame.estimable.to_numpy(bool)
    denom=float(np.sum(frame.full_logFC.to_numpy(float)**2))
    nrmse=math.sqrt(float(np.sum((frame.loc[ok,'logFC']-frame.loc[ok,'full_logFC'])**2))/
                    float(np.sum(frame.loc[ok,'full_logFC']**2))) if ok.any() else np.nan
    return {'n_full_discoveries':len(frame),'n_retained':int(frame.retained.sum()),'retention_fraction':float(frame.retained.mean()),
            'n_not_estimable':int((~frame.estimable).sum()),'n_direction_reversed':int((frame.retention_status=='direction_reversed').sum()),
            'n_FDR_only':int((frame.retention_status=='FDR_cutoff').sum()),'n_effect_only':int((frame.retention_status=='effect_cutoff').sum()),
            'n_both_cutoffs':int((frame.retention_status=='FDR_and_effect_cutoff').sum()),
            'same_direction_fraction_fixed_denominator':float(frame.same_direction.mean()),
            'logFC_NRMSE_strict':nrmse if ok.all() else np.nan,'logFC_NRMSE_available':nrmse,
            'logFC_coverage':float(ok.mean()),'reference_logFC_squared_sum':denom}

def layout_rows(rows):
    locations=[]; labels=[]; headers=[]; y=0
    for module in MODULES:
        subset=rows[rows.module.eq(module)]
        if not len(subset): continue
        headers.append((y,module));y+=1.15
        for r in subset.itertuples(index=False):
            locations.append((int(r.reference_id),y))
            labels.append(f'{r.gene} · {r.cell_type} · {"AS" if r.ancestry=="Asian" else "EU"}')
            y+=1
        y+=.55
    return locations,labels,headers,y

def make_grid(rows,comparisons,designs,repeat,title=None):
    fig,axes=plt.subplots(3,3,figsize=(11.2,15.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.255,right=.967,top=.959,bottom=.105,wspace=.19,hspace=.22)
    locations,labels,headers,height=layout_rows(rows)
    ids=[r for r,y in locations];ys=np.array([y for r,y in locations])
    norm=Normalize(-3,3);cmap=plt.get_cmap('RdBu_r')
    for i,g in enumerate([.30,.50,.75]):
        for j,l in enumerate([.20,.40,.60]):
            ax=axes[i,j]
            design=designs[np.isclose(designs.tau_G,g)&np.isclose(designs.tau_L,l)].iloc[0]
            frame=comparisons[(str(design.dataset_id),repeat)].set_index('reference_id').loc[ids]
            full_colors=cmap(norm(frame.full_logFC))
            ax.scatter(np.zeros(len(ids)),ys,s=27,c=full_colors,linewidths=.4,edgecolors='#74808c',zorder=3)
            for status,mask in [('retained',frame.retained.to_numpy(bool)),
                                 ('not_retained',(frame.estimable&~frame.retained).to_numpy(bool)),
                                 ('not_estimable',(~frame.estimable).to_numpy(bool))]:
                color=cmap(norm(frame.loc[mask,'logFC']))
                if status=='not_estimable':
                    ax.scatter(np.ones(mask.sum()),ys[mask],s=24,marker='x',c='#777777',linewidths=.9,zorder=3)
                else:
                    points=ax.scatter(np.ones(mask.sum()),ys[mask],s=27,facecolors=color if status=='retained' else 'none',
                               edgecolors='#74808c' if status=='retained' else color,linewidths=.4 if status=='retained' else .85,zorder=3)
                    if status=='not_retained':
                        points.set_path_effects([path_effects.Stroke(linewidth=1.35,foreground='#85909b'),path_effects.Normal()])
            ax.set_xlim(-.35,1.35);ax.set_ylim(height-.4,-.8)
            ax.set_xticks([0,1],['Full','Design']);ax.tick_params(axis='x',length=0,labelbottom=True,pad=5)
            ax.set_yticks(ys,labels,fontsize=7.1);ax.tick_params(axis='y',length=0,pad=5,labelleft=j==0)
            for y,module in headers:
                ax.axhline(y-.3,color='#dce2e8',lw=.65,zorder=0)
                if j==0:
                    ax.text(-.44,y,module.replace('Monocyte','Mono.'),ha='right',va='center',fontsize=8,
                            fontweight='bold',color=COLORS[module],clip_on=False)
            for side in ax.spines:ax.spines[side].set_visible(False)
            if i==0:ax.set_title(f'Local = {l:.2f}',fontsize=12,fontweight='bold',pad=11)
            if j==0:
                pos=ax.get_position()
                fig.text(.025,(pos.y0+pos.y1)/2,f'Global = {g:.2f}',rotation=90,ha='center',va='center',fontsize=12,fontweight='bold')
    handles=[Line2D([],[],marker='o',linestyle='none',markerfacecolor='#555555',markeredgecolor='#555555',label='Retained'),
             Line2D([],[],marker='o',linestyle='none',markerfacecolor='none',markeredgecolor='#555555',label='Not retained'),
             Line2D([],[],marker='x',linestyle='none',color='#777777',label='Not estimable')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.55,.055),ncol=3,frameon=False,fontsize=9)
    cax=fig.add_axes([.40,.034,.31,.010])
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',extend='both')
    cb.set_ticks([-3,0,3]);cb.set_label('SLE vs healthy log₂ fold change',fontsize=9,labelpad=2);cb.ax.tick_params(labelsize=8,length=2)
    if title:fig.suptitle(title,fontsize=11,y=.995)
    return fig

def main(out):
    if (out/'ANALYSIS_STATUS.json').exists(): raise FileExistsError('Completed analysis is immutable')
    assert json.loads((out/'EDGER_DESIGNS_STATUS.json').read_text())['status']=='PASS'
    lock=json.loads((out/'REFERENCE_AND_DISPLAY_LOCK.json').read_text())
    for n,digest in lock['files'].items(): assert sha256(out/n)==digest
    ref=pd.read_csv(out/'FULL_DISCOVERIES_LOCK.csv');display=pd.read_csv(out/'DISPLAY_ROWS_LOCK.csv')
    runs=pd.read_csv(out/'RUN_MANIFEST.csv');designs=pd.read_csv(out/'THRESHOLD_DESIGNS.csv')
    full=read_run(out,'full');comparisons={};allrows=[];summary=[];module_summary=[];genome_summary=[]
    p_audit=[]
    for run in runs.itertuples(index=False):
        result=full if run.run_id=='full' else read_run(out,run.run_id)
        for (ct,anc),family in result.groupby(['cell_type','ancestry']):
            checked=false_discovery_control(family.PValue.to_numpy(float),method='bh')
            np.testing.assert_allclose(checked,family.FDR,rtol=1e-9,atol=1e-12)
            expected=family.status.eq('estimable')&family.FDR.lt(.05)&family.logFC.abs().gt(.5)
            np.testing.assert_array_equal(expected,family.is_DE)
            p_audit.append({'run_id':run.run_id,'cell_type':ct,'ancestry':anc,'family_size':len(family),'BH_max_abs_difference':float(np.max(np.abs(checked-family.FDR)))})
        frame=compare(ref,result);frame['dataset_id']=run.dataset_id;frame['repeat']=run.repeat
        comparisons[(run.dataset_id,run.repeat)]=frame
        allrows.append(frame)
        summary.append(dict(dataset_id=run.dataset_id,repeat=run.repeat,**metrics(frame)))
        for module,group in frame.groupby('module',sort=False):
            module_summary.append(dict(dataset_id=run.dataset_id,repeat=run.repeat,module=module,**metrics(group)))
        genome=full[['raw_index','cell_type','ancestry','logFC','is_DE']].rename(columns={'logFC':'full_logFC','is_DE':'full_is_DE'}).merge(
                 result,on=['raw_index','cell_type','ancestry'],validate='one_to_one')
        assert len(genome)==len(full)
        recovered=genome.full_is_DE & genome.is_DE & (np.sign(genome.full_logFC)==np.sign(genome.logFC))
        genome_summary.append({'dataset_id':run.dataset_id,'repeat':run.repeat,'n_Full_DE':int(genome.full_is_DE.sum()),
              'n_design_DE':int(genome.is_DE.sum()),'n_same_sign_overlap':int(recovered.sum()),
              'retention_fraction':float(recovered.sum()/genome.full_is_DE.sum()),
              'Full_overlap_precision_not_truth':float(recovered.sum()/genome.is_DE.sum()) if genome.is_DE.any() else np.nan})
    allrows=pd.concat(allrows,ignore_index=True);allrows.to_csv(out/'DETECTION_RETENTION_ALL_REPEATS.csv',index=False)
    summary=pd.DataFrame(summary);summary.to_csv(out/'DETECTION_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(module_summary).to_csv(out/'MODULE_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(genome_summary).to_csv(out/'ALL_GENOME_RETENTION_METRICS.csv',index=False)
    pd.DataFrame(p_audit).to_csv(out/'BH_AND_DE_RULE_AUDIT.csv',index=False)
    expanded=designs.merge(summary,on='dataset_id',validate='many_to_many')
    assert len(expanded)==27
    expanded.to_csv(out/'THRESHOLD_RETENTION_ALL_REPEATS.csv',index=False)
    grouped=expanded.groupby(['threshold_id','tau_G','tau_L','dataset_id','budget_fraction_of_original'],sort=False)
    averages=grouped.agg(retention_mean=('retention_fraction','mean'),retention_min=('retention_fraction','min'),
                        retention_max=('retention_fraction','max'),n_Full=('n_full_discoveries','first'),
                        n_retained_mean=('n_retained','mean'),n_not_estimable_mean=('n_not_estimable','mean'),
                        logFC_NRMSE_available_mean=('logFC_NRMSE_available','mean')).reset_index()
    averages.to_csv(out/'THRESHOLD_RETENTION_SUMMARY.csv',index=False)
    # The displayed panel is illustrative, not the denominator of the main metric.
    main_source=allrows[allrows.reference_id.isin(display.reference_id)].merge(display[['reference_id','display_row']],on='reference_id')
    main_source.to_csv(out/'FIGURE_DISPLAY_SOURCE_ALL_REPEATS.csv',index=False)
    fig=make_grid(display,comparisons,designs,0)
    for ext in ['png','pdf','svg']:
        fig.savefig(out/'figures'/f'Figure_SLE_DE_retention_3x3.{ext}',dpi=320,facecolor='white')
    fig.savefig(out/'figures/Figure_SLE_DE_retention_3x3_preview.png',dpi=115,facecolor='white');plt.close(fig)
    with PdfPages(out/'figures/Figure_SLE_DE_retention_all_repeats.pdf') as pdf:
        for rep in range(3):
            fig=make_grid(display,comparisons,designs,rep,title=f'Sampling repeat {rep+1}')
            pdf.savefig(fig,facecolor='white');plt.close(fig)
    with PdfPages(out/'figures/Figure_SLE_DE_retention_complete_catalog.pdf') as pdf:
        for start in range(0,len(ref),32):
            page=ref.iloc[start:start+32]
            fig=make_grid(page,comparisons,designs,0,title=f'All reference discoveries · {start+1}–{min(start+32,len(ref))} / {len(ref)}')
            pdf.savefig(fig,facecolor='white');plt.close(fig)
    # A separate compact summary; it does not clutter the requested main grid.
    fig,ax=plt.subplots(figsize=(4.6,4.1));mat=np.zeros((3,3))
    for i,g in enumerate([.3,.5,.75]):
        for j,l in enumerate([.2,.4,.6]):
            r=averages[np.isclose(averages.tau_G,g)&np.isclose(averages.tau_L,l)].iloc[0];mat[i,j]=r.retention_mean
    im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues')
    for i in range(3):
        for j in range(3):ax.text(j,i,f'{mat[i,j]:.1%}',ha='center',va='center',color='white' if mat[i,j]>.55 else '#162331',fontsize=14)
    ax.set_xticks(range(3),['0.20','0.40','0.60']);ax.set_yticks(range(3),['0.30','0.50','0.75'])
    ax.set_xlabel('Local threshold');ax.set_ylabel('Global threshold');ax.set_title('Full discoveries retained',fontsize=12)
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/'figures'/f'Figure_SLE_DE_retention_rate_3x3.{ext}',dpi=250)
    plt.close(fig)
    sources=json.loads((out/'DE_PROTOCOL_LOCK.json').read_text())['source_sha256']
    changed=[p for p,d in sources.items() if sha256(Path(p))!=d]
    if changed:raise AssertionError(f'Input/source changed: {changed}')
    audit={'status':'PASS_DATA_AND_STATISTICAL_AUDIT','historical_inputs_unchanged':True,
           'reference_and_display_frozen_before_low_design_fits':lock['all_downsample_statistics_absent'],
           'n_reference':len(ref),'n_display':len(display),'n_threshold_repeat_rows':len(expanded),
           'n_test_families_audited':len(p_audit),'BH_and_DE_rules_independently_recomputed':True,
           'all_3_repeats_reported':True,'fixed_reference_denominator':True,'missing_not_dropped':True,
           'primary_repeat0_locked':True,'color_scale':[-3,3],
           'n_display_effects_beyond_color_limits':int((main_source.logFC.abs()>3).sum()),
           'paper_direction_agreement_among_Full_discoveries':float(ref.paper_direction_agrees.mean()),
           'visual_review':'pending'}
    dump(out/'INDEPENDENT_AUDIT.json',audit)
    shutil.copy2(Path(__file__),out/'source_snapshot'/Path(__file__).name)
    dump(out/'ANALYSIS_STATUS.json',{'status':'COMPUTED_AWAITING_VISUAL_REVIEW','n_reference':len(ref),'n_display':len(display)})
    print(averages.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--outdir',type=Path,default=OUT);a=p.parse_args();main(a.outdir)
