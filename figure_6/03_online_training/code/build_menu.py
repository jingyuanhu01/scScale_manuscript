from pathlib import Path
import numpy as np,pandas as pd,json,hashlib,sys
H=Path(__file__).resolve().parent;B=H.parent;CFG=json.loads((H/'MANIFEST.json').read_text());rng=np.random.default_rng(20261122)
q=pd.read_csv(H/'conditions.csv');allq=q.copy();q=q[q.eligible].copy().set_index('pair_id',drop=False);f=pd.read_csv(B/'structured_batches_min250_old1_20261121/conditions_and_similarities.csv').set_index('pair_id');q['Sc']=f.Sc;q['Sd']=f.Sd;features=f.copy()
caps=q.candidate_cells.to_dict()
for e in CFG['common_prefix']:caps[e['pair_id']]-=e['cells']
use={int(j):0 for j in q.index};families=['oldxold','newxold','oldxnew','newxnew','mixed','random'];pools={f:q.index[q.family==f].to_numpy() for f in families[:4]};pools['random']=q.index.to_numpy();catalog=[];alloc=[];signatures=set();skipped=[]
source=(B/'structured_batches_min250_old1_20261121/generate.py').read_text();block=source[source.index('def support('):source.index("a=pd.DataFrame(alloc)")]
# Reuse the audited generator definitions and loop; suppress its file writes until our checks finish.
exec(compile(block,'audited_menu_generator','exec'))
a=pd.DataFrame(alloc);cat=pd.DataFrame(catalog);assert set(a.pair_id)<=set(q.index) and a.cells.min()>=250
cat.to_csv(H/'batch_catalog.csv',index=False);a.to_csv(H/'batch_allocations.csv',index=False);q.to_csv(H/'conditions_and_similarities.csv',index=False)
# Full-budget cumulative optimization from post-prefix counts; preserve the established four-start search.
sys.path.insert(0,str(B/'acquisition_structured_pilot_seed0_20261120'));from cumulative_optimizer import Problem,knapsack
import frozen_policy
mat=np.zeros((len(cat),4136),dtype=np.int64);ix={b:i for i,b in enumerate(cat.batch_id)};mat[a.batch_id.map(ix),a.pair_id]=a.cells
initial=allq.pilot_cells.to_numpy();available=allq.candidate_cells.to_numpy()
for e in CFG['common_prefix']:initial[e['pair_id']]+=e['cells'];available[e['pair_id']]-=e['cells']
sc=features.groupby('line_index').Sc.first().reindex(range(44)).to_numpy();sd=features.groupby('drug_index').Sd.first().reindex(range(94)).to_numpy();p=json.loads((H/'PARAMETERS.json').read_text());amp=p['A']*np.exp(p['intercept']+p['beta_cell']*sc[allq.line_index]+p['beta_drug']*sd[allq.drug_index])
prob=Problem(mat,cat.total_cells.to_numpy()//1000,initial,available,allq.line_index,allq.drug_index,amp,p['s'],p['theta_cell_per_1000'],p['theta_drug_per_1000'])
starts=[prob.greedy(496,k,0) for k in [1,0,.5]];bound,plans=knapsack(prob.costs,prob.marginals(),496);dp=plans[496];starts.append(dp if np.isfinite(prob.score(dp)) else starts[0]);best=None
for i,start in enumerate(starts):
 plan,score,accepted=prob.improve(start,496,202611220+i,iterations=30000);print('PLAN SEARCH',i,score,accepted,flush=True)
 if best is None or score>best[1]:best=(plan,score)
counts=initial.copy();rows=[]
for k,j in enumerate(best[0]):
 delta=mat[j];log,*_=frozen_policy.log_scores(counts,allq.line_index.to_numpy(),allq.drug_index.to_numpy(),sc,sd,p,batch_cells=np.maximum(delta,1));row=cat.iloc[j].to_dict();row['predicted_increment']=float(np.exp(log[delta>0]).sum());rows.append(row);counts+=delta
plan=pd.DataFrame(rows);assert plan.total_cells.sum()==496000;assert np.all(counts-initial<=available);plan.to_csv(H/'ITERATIVE_PLAN.csv',index=False)
CFG['plan_sha256']=hashlib.sha256((H/'ITERATIVE_PLAN.csv').read_bytes()).hexdigest();CFG['menu_actions']=len(cat);(H/'MANIFEST.json').write_text(json.dumps(CFG,indent=2));(H/'MENU_READY.json').write_text(json.dumps({'passed':True,'actions':len(cat),'eligible_pairs':len(q),'prefix_cells':4000,'policy_cells':496000,'full_budget':500000,'optimizer':'four starts x30000 proposals','global_optimum_certified':False},indent=2));print('MENU READY',len(cat),flush=True)
