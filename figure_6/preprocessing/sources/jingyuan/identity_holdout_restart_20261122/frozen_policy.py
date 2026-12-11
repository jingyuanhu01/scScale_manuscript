"""Selected shared-beta policy with direct cell counts (no mixture multiplier)."""
import numpy as np

def pair_kernel(ncd, batch_cells, s):
    n_eff = np.asarray(ncd, dtype=float)
    delta_eff = batch_cells
    return np.log1p(delta_eff / ((n_eff+s)*(n_eff+s+delta_eff+1)))

def log_scores(counts, line, drug, similarity_cell, similarity_drug, params, batch_cells=250):
    counts=np.asarray(counts)
    assert np.all(counts>=0)
    lc=np.bincount(line,weights=counts,minlength=len(similarity_cell))
    dc=np.bincount(drug,weights=counts,minlength=len(similarity_drug))
    kernel=pair_kernel(counts,batch_cells,params['s'])
    score=(np.log(params['A'])+params['intercept']
           +params['beta_cell']*similarity_cell[line]
           +params['beta_drug']*similarity_drug[drug]
           -params['theta_cell_per_1000']*lc[line]/1000
           -params['theta_drug_per_1000']*dc[drug]/1000
           +np.log(kernel))
    assert np.isfinite(score).all() and np.all(kernel>0)
    return score,kernel,lc,dc
