"""Metadata-only prospective split, and admitted pilot/control expression preparation."""
import argparse
import json
import shutil
import numpy as np
import pandas as pd
from common import CODE,WORK,ROOT,PANEL,OLD,save,sha,seed,verify


def metadata():
    assert not (ROOT/'PROTOCOL.json').exists(),'Preserve frozen protocol'
    for d in ['data','plan','logs','training','raw_controls','se_controls','labels','results']:(ROOT/d).mkdir(parents=True,exist_ok=True)
    panel=json.loads((PANEL/'PANEL.json').read_text())
    oldpilot=pd.read_csv(WORK/'tahoe_novelty_optimal_design_20261025/state_gain_calibration_v1/../state_comparison_preparation_v1/data/groups.csv')
    # Retain the six original pilot drugs, then add distinct annotated mechanisms.
    pilot=set(oldpilot.loc[oldpilot.split=='pilot','drug'])
    mechanisms=panel['mechanisms'];seen={mechanisms[x] for x in pilot}
    for drug in sorted(panel['drugs']):
        if len(pilot)==10:break
        if mechanisms[drug] not in seen:pilot.add(drug);seen.add(mechanisms[drug])
    for drug in sorted(panel['drugs']):
        if len(pilot)==10:break
        pilot.add(drug)
    assert len(pilot)==10
    groups=pd.read_csv(PANEL/'groups.csv');groups=groups[groups.plate=='plate6'].copy()
    lines=sorted(panel['cell_lines']);drugs=sorted(panel['drugs']);assert len(lines)==len(drugs)==20
    groups['condition']=[-1 if r.kind=='control' else lines.index(r.cell_name)*20+drugs.index(r.drug) for r in groups.itertuples()]
    groups['pilot']=groups.drug.isin(pilot)&groups.kind.eq('treated')
    assert groups.pilot.sum()==200
    groups.to_csv(ROOT/'data/groups.csv',index=False)
    allcells=pd.read_parquet(PANEL/'cells.parquet')
    final=[]
    for g in pd.read_csv(PANEL/'groups.csv').query("plate == 'plate14'").itertuples():
        c=allcells[allcells.group_id==g.group_id].copy();assert len(c)==1000
        n=1000 if g.kind=='control' else 200
        c=c.iloc[np.random.default_rng(seed('FINAL_UID',g.group_id)).permutation(1000)[:n]].copy()
        c['condition']=-1 if g.kind=='control' else lines.index(g.cell_name)*20+drugs.index(g.drug);c['kind']=g.kind;c['drug']=g.drug
        final.append(c)
    pd.concat(final,ignore_index=True).to_parquet(ROOT/'plan/FINAL_TEST_UIDS.parquet',index=False)
    cells=allcells[allcells.plate=='plate6'].copy()
    assert cells.cell_uid.is_unique
    manifests=[]
    for g in groups.itertuples():
        c=cells[cells.group_id==g.group_id].sort_values('group_cell_index').copy();assert len(c)==1000
        assert c.group_cell_index.tolist()==list(range(1000))
        order=np.random.default_rng(seed('UID_ORDER',g.group_id,20261026)).permutation(1000)
        c=c.set_index('group_cell_index').loc[order].reset_index()
        c['order']=np.arange(1000);c['condition']=g.condition;c['drug']=g.drug;c['kind']=g.kind
        c['role']='control' if g.kind=='control' else 'unused'
        if g.kind=='treated':
            c.loc[c.order<750,'role']='acquisition_pool'
            if g.pilot:c.loc[c.order<250,'role']='pilot_train'
            if g.pilot:
                c.loc[(c.order>=750)&(c.order<850),'role']='checkpoint_validation'
                c.loc[(c.order>=850)&(c.order<950),'role']='gain_validation'
        manifests.append(c)
    cells=pd.concat(manifests,ignore_index=True)
    cells.to_parquet(ROOT/'plan/CELL_ROLES.parquet',index=False)
    cells[cells.kind=='control'].to_parquet(ROOT/'plan/SE_CONTROL_UIDS.parquet',index=False)
    pd.read_csv(OLD/'gene_vocabulary.csv').to_csv(ROOT/'data/SE_GENE_VOCABULARY.csv',index=False)
    shutil.copy2(PANEL/'genes.csv',ROOT/'data/OUTPUT_GENES.csv')
    # Existing immutable plate6 shard metadata, not candidate expression.
    shutil.copy2(OLD/'source_shards.json',ROOT/'plan/RAW_CONTROL_SOURCE_SHARDS.json')
    save(ROOT/'plan/PANEL_FROZEN.json',dict(cell_lines=lines,drugs=drugs,pilot_drugs=sorted(pilot),pilot_conditions=200,
        pilot_cells=50000,controls=20000,checkpoint_validation=20000,gain_validation=20000,
        selection='Retain original six pilot drugs, add distinct mechanisms in lexical order; metadata only',
        candidate_expression_read=False,final_test_expression_read=False))
    vendor=ROOT/'vendor'
    shutil.copytree(WORK/'tahoe_fixed_cell_budget_20261023/runtime_vendor/state',vendor/'state',dirs_exist_ok=True)
    build_scenarios(groups)
    save(ROOT/'METADATA_READY.json',dict(status='PASS_METADATA_SPLITS',pilot=50000,control=20000,
        validation_UIDs_disjoint=True,final_test_plate='plate14',final_expression_read=False))


def build_scenarios(groups):
    pilot=groups[groups.pilot].sort_values('condition').condition.to_numpy(int)
    rng=np.random.default_rng(seed('NEW_SE_CALIBRATION',20261026));perm=rng.permutation(pilot)
    fit_ids=perm[:25];tune_ids=perm[25:35];audit_ids=perm[35:45]
    roles=[('fit',n,fit_ids[(i%5)*5:(i%5+1)*5]) for i,n in enumerate([10000,20000,30000,40000,45000,45000,40000,20000,10000,30000])]
    roles += [('tune',n,tune_ids[i*5:i*5+5]) for i,n in enumerate([20000,40000])]
    roles += [('audit',n,audit_ids[i*5:i*5+5]) for i,n in enumerate([25000,45000])]
    states=[];runs=[]
    for si,(role,N,actions) in enumerate(roles):
        counts=np.zeros(400,dtype=int)
        fixed=np.array([0,0,100,150,200]);fixed=np.roll(fixed,si%5)
        counts[actions]=fixed
        others=np.setdiff1d(pilot,actions);remaining=N-int(counts.sum())
        while remaining:
            candidates=others[counts[others]<250]
            additions=np.minimum(rng.multinomial(remaining//50,np.ones(len(candidates))/len(candidates))*50,250-counts[candidates])
            counts[candidates]+=additions;remaining-=int(additions.sum())
        assert counts.sum()==N and counts.max()<=250
        acts=[dict(condition=int(j),block=250 if counts[j]==0 else 100 if counts[j]<=150 else 50) for j in actions]
        states.append(dict(state=si,role=role,n=N,counts=counts.tolist(),actions=acts))
        for s in ([201,202] if role=='audit' else [201]):
            for vi,act in enumerate([None]+acts):
                rid=f's{si:02d}_'+('base' if act is None else f'a{vi-1:02d}')+f'_seed{s}'
                runs.append(dict(run_id=rid,state=si,role=role,training_seed=s,variant='base' if act is None else 'a'+str(vi-1),
                    condition=None if act is None else act['condition'],block=0 if act is None else act['block']))
    assert len(runs)==96
    save(ROOT/'plan/CALIBRATION_STATES.json',dict(states=states,fit_labels=50,tune_labels=10,audit_labels=20,
        actual_training_fits=96,actions_frozen_before_expression=True))
    pd.DataFrame(runs).to_csv(ROOT/'plan/CALIBRATION_RUNS.csv',index=False)


def freeze():
    assert (ROOT/'METADATA_READY.json').exists()
    sources=list(CODE.glob('*.py'))+list(CODE.glob('*.sbatch'))+list((ROOT/'vendor').rglob('*.py'))
    metadata=[ROOT/'plan/CELL_ROLES.parquet',ROOT/'plan/SE_CONTROL_UIDS.parquet',ROOT/'plan/FINAL_TEST_UIDS.parquet',ROOT/'data/groups.csv',
        ROOT/'data/OUTPUT_GENES.csv',ROOT/'data/SE_GENE_VOCABULARY.csv',ROOT/'plan/PANEL_FROZEN.json',
        ROOT/'plan/CALIBRATION_STATES.json',ROOT/'plan/CALIBRATION_RUNS.csv',ROOT/'plan/RAW_CONTROL_SOURCE_SHARDS.json',ROOT/'ASSETS_VERIFIED.json',
        ROOT/'SOURCE_ARRAY_IDENTITY.json',ROOT/'RUNTIME_DEPENDENCIES.json',ROOT.parent/'tahoe_STATE_gain_calibration_20261026_v1/data/PANEL_FEATURES.npy',
        ROOT.parent/'tahoe_STATE_gain_calibration_20261026_v1/TRAINING_CONFIG.json']
    p=dict(revision='STATE_SE600M_input_gene_output_pilot20x10_v2',authorized=True,
        method_id='hard-min-own-state-ac-v1',predictor='Frozen official SE-600M control inputs + independently trained STATE ST gene output',
        SE_repo='arcinstitute/SE-600M',SE_revision='5a9a80f44f7ce32ce57059933ef0d735d7c10ce5',
        SE_checkpoint_SHA256='b49bab144471f3b9318e1a661fb7b78bfa5110b500aee5c89d660f5f5927b7a5',
        SE_inference_asset='Official model.safetensors',SE_inference_SHA256='3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de',
        pilot=[20,10],candidate_panel=[20,20],pilot_cells_per_condition=250,pilot_treated_cells=50000,
        comparison_methods=['hard-min-own-state-ac-v1','Random'],budgets=[25000,50000,100000],seeds=[301,302,303],
        block=250,max_own_treated_cells=750,common_controls=20000,query_controls_per_line=512,
        calibration=dict(fit=50,tune=10,audit=20,training_fits=96,seed=201,audit_seed=202,negative_gains_retained=True),
        training=dict(architecture='state_sm',hidden_dim=672,ST_input_dim=2048,ST_output_dim=1977,predict_residual=False,
            max_steps=40000,min_steps=10000,finetune_min_steps=5000,patience_updates=5000,validation_every=250,checkpoint_every=1000,
            learning_rate=1e-4,sets_per_step=16,cells_per_set=128,loss='energy',precision='BF16 forward / FP32 distribution loss',
            selection='minimum macro checkpoint-validation gene-response MSE',
            warmstart='All method/budget fits start independently from the same seed-specific pilot ST weights; Adam reset'),
        gene_output='Inherited 1977-gene axis, matched-depth thinning and panel-total normalize1e4/log1p; not native full-transcriptome reproduction',
        SE_input='Native full-transcriptome raw control counts only, no treated-response encoding required for this gene-output variant',
        qualification='SE pretraining configuration includes Tahoe; all methods share the same fixed external prior',
        final_test='Source-plate6 predicted treatment-minus-control response compared to held-out plate14 response; expression read only after all main checkpoints frozen',
        final_primary_metric='Macro gene-response MSE over all 400 conditions; also report 200 pilot-excluded-drug conditions, signed Pearson and information proxy',
        score_selection='fit/tune only; retain diagnostic failures and run the preplanned comparison without audit tuning',
        source_hashes={str(x):sha(x) for x in sources},metadata_hashes={str(x):sha(x) for x in metadata})
    save(ROOT/'PROTOCOL.json',p)


def data():
    verify();groups=pd.read_csv(ROOT/'data/groups.csv');cells=pd.read_parquet(ROOT/'plan/CELL_ROLES.parquet')
    for g in groups.itertuples():
        if g.kind!='control' and not g.pilot:continue
        p=ROOT/'data'/f'g{g.group_id}.npz'
        if p.exists():continue
        c=cells[cells.group_id==g.group_id].sort_values('order')
        # Mmap permits copying only admitted row indices; no unselected expression is used.
        x=np.load(PANEL/'normalized'/f'g{g.group_id:03d}.npy',mmap_mode='r')
        if g.kind=='control':
            np.savez_compressed(p,train=np.array(x[c.group_cell_index.to_numpy()],copy=True))
        else:
            arrays={role:np.array(x[c.loc[c.role==role,'group_cell_index'].to_numpy()],copy=True)
                    for role in ['pilot_train','checkpoint_validation','gain_validation']}
            assert arrays['pilot_train'].shape==(250,1977)
            np.savez_compressed(p,**arrays)
    save(ROOT/'PILOT_GENE_DATA_READY.json',dict(pilot=50000,checkpoint_validation=20000,gain_validation=20000,controls=20000,
        source='admitted UID indexed rows only',test_expression_read=False))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['metadata','freeze','data']);v=a.parse_args()
    globals()[v.mode]()
