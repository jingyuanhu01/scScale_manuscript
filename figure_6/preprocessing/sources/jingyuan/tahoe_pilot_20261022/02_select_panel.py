#!/usr/bin/env python3
"""Freeze a small, coverage-based panel before inspecting response information."""
import hashlib, json, pathlib
import pandas as pd
W=pathlib.Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_pilot_20261022')
O=W/'panel';O.mkdir(exist_ok=True)
a=pd.read_csv(W/'metadata_audit/condition_counts.csv');a['drug_clean']=a.drug.str.strip()
drugs=pd.read_csv(W/'metadata_audit/drugs.csv');drugs['drug_clean']=drugs.drug.str.strip();assert drugs.drug_clean.is_unique
LINES=['SW480','NCI-H460','AsPC-1','A-172','HEC-1-A','A498']
DRUGS=['Rapamycin','Temsirolimus','Tofacitinib','Raltitrexed','Vinblastine (sulfate)','Tucidinostat','Retinoic acid','Triamcinolone']
b=a[a.cell_name.isin(LINES)&a.drug_clean.isin(DRUGS)&a.dose.eq(5)&a.unit.eq('uM')&a.n_agents.eq(1)].copy()
assert len(b)==6*8*2
assert not b.duplicated(['plate','cell_name','drug_clean']).any()
assert b.n_cells.min()>=1024
b['role']='off_cross_holdout'
b.loc[b.plate.eq('plate6')&(b.cell_name.eq('SW480')|b.drug_clean.eq('Rapamycin')),'role']='pilot_cross'
b.loc[b.plate.eq('plate14'),'role']='independent_plate_validation'
b['cell_line_id']=b.cell_line
b=b.merge(drugs[['drug_clean','moa-fine','targets']],on='drug_clean',how='left',validate='many_to_one')
assert b['moa-fine'].notna().all()
b.to_csv(O/'conditions.csv',index=False)
b[b.role.eq('pilot_cross')].to_csv(O/'pilot_conditions.csv',index=False)
b[b.role.eq('off_cross_holdout')].to_csv(O/'off_cross_conditions.csv',index=False)
b.pivot_table(index='cell_name',columns='drug_clean',values='n_cells',aggfunc='min',observed=True).reindex(index=LINES,columns=DRUGS).astype(int).to_csv(O/'coverage_min_across_plates.csv')
controls=a[a.cell_name.isin(LINES)&a.drug_clean.eq('DMSO_TF')&a.dose.eq(0)&a.unit.eq('uM')].copy()
controls.to_csv(O/'control_samples.csv',index=False)
cs=controls.groupby(['plate','cell_name'],observed=True).n_cells.sum().reset_index(name='n_control_cells')
assert len(cs)==12 and cs.n_control_cells.min()>=2048
cs.to_csv(O/'control_counts.csv',index=False)
line_rows=[]
for name in LINES:
 x=b[b.cell_name.eq(name)];c=cs[cs.cell_name.eq(name)]
 line_rows.append({'cell_line':name,'organ':x.Organ.iloc[0],'min_treated_per_plate_condition':int(x.n_cells.min()),'max_treated_per_plate_condition':int(x.n_cells.max()),'min_pooled_controls_per_plate':int(c.n_control_cells.min()),'available_treated_cells_both_plates':int(x.n_cells.sum())})
pd.DataFrame(line_rows).to_csv(O/'cell_line_summary.csv',index=False)
b[['drug_clean','moa-fine','targets']].drop_duplicates().to_csv(O/'drug_summary.csv',index=False)
config={'status':'PANEL_FROZEN_BEFORE_RESPONSE_ANALYSIS','cell_lines':LINES,'drugs':DRUGS,'dose':5,'dose_unit':'uM','plates':['plate6','plate14'],'anchor_cell_line':'SW480','anchor_drug':'Rapamycin','pilot_conditions':13,'off_cross_conditions':35,'validation_plate_conditions':48,'available_treated_cells':int(b.n_cells.sum()),'available_control_cells':int(controls.n_cells.sum()),'minimum_cells_per_condition_per_plate':int(b.n_cells.min()),'minimum_controls_per_line_plate':int(cs.n_control_cells.min()),'pilot_fit_cell_grid':[32,64,96,128,192,256],'validation_cell_grid':[32,64,96,128,192,256,384,512],'reference_cells_per_condition':512,'max_treated_cells_per_condition_per_plate':1024,'max_control_cells_per_line_per_plate':2048,'maximum_materialized_cells':122880,'pilot_expression_used_for_selection':False,'selection_basis':'Coverage in both plates, six distinct organ labels, seven metadata MOAs; no response scores or fitted ceilings consulted. Rapamycin/Temsirolimus retained as within-MOA comparison. SW480 chosen for strong minimum coverage among these drugs.','dose_caveat':'Fixed 5 uM is a feasibility slice, not an optimal or equitoxic dose. High dose can cause context-dependent survival and off-target effects.','inference_caveat':'With one anchor drug and one anchor line, the marginal estimates are anchor-conditional, not drug-averaged or cell-line-averaged population marginals.','baseline_for_additive_test':'Use anchor contrasts for an identifiable cross prediction: Iinf(c,d) = Iinf(c,d0) + Iinf(c0,d) - Iinf(c0,d0). Any common baseline can then be subtracted for the excess score.','leakage_policy':'Fit transforms, feature selection and scores using pilot cross only; off-cross expression and all plate14 responses remain hidden until rankings are frozen. Same gene/representation and reference procedure across curves.','ceiling_caveat':'Pilot grid may not identify the plateau. Bootstrap intervals and boundary/nonidentifiability flags required; do not force positive excess.','source_revision':'349e2a55f5538a3e73b32a06c6bdd8e9e87011e8','metadata_count_sha256':hashlib.sha256((W/'metadata_audit/condition_counts.csv').read_bytes()).hexdigest()}
(O/'panel.json').write_text(json.dumps(config,indent=2)+'\n')
print(pd.DataFrame(line_rows).to_string(index=False))
print(json.dumps({k:config[k] for k in ['pilot_conditions','off_cross_conditions','available_treated_cells','available_control_cells','minimum_cells_per_condition_per_plate','minimum_controls_per_line_plate']},indent=2))
