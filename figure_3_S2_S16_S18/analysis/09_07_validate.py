"""Independent completeness/alignment checks; does not stand in for visual review."""
import argparse,json,ast
import numpy as np
import pandas as pd
from common import *

def main(pilot=False):
    jobs=pd.read_csv(WORK/'manifests/jobs.csv')
    if pilot:os.environ['F3S_PILOT']='1'
    if pilot:jobs=jobs[(jobs.training_seed==0)&(jobs.view_id=='snapshot_f015')]
    rows=[]
    for _,r in jobs.iterrows():
        out=output_path(r);assert (out/'FEATURES_SUCCESS').exists(),str(out)
        a=json.loads((out/'training_audit.json').read_text());assert a['configuration']['n_latent']==30;assert a['reference_used_for_query_training'] is False
        assert sha(view_path(r))==r.matrix_sha256==a['matrix_sha256']
        z=np.load(out/'latent.npz');m=pd.read_csv(WORK/'inputs'/r.cohort/'metadata.csv.gz')
        assert np.array_equal(z['cell_id'],m.cell_id.astype(str));assert z['scores'].shape==(len(m),30);assert np.isfinite(z['scores']).all()
        if r.cohort!='separation':
            x=np.load(out/'decoded.npz')['expression'];assert x.shape==(r.n_cells,r.n_genes);assert np.isfinite(x).all();assert (x>=0).all();assert np.allclose(x.sum(1),1,atol=1e-4)
        if r.cohort=='native':
            features=np.load(out/'features.npz')
            for key in features.files:assert np.isfinite(features[key]).all(),(r.job_index,key)
            assert features['clustering'].shape==(len(m),4)
            assert features['pseudotime_basis'].shape==(len(m),5)
            assert features['network'].shape==(r.n_genes,8)
            for task in ('clustering','pseudotime','network','latent'):
                rep=pd.read_csv(out/f'{task}_representation.csv.gz');assert np.isfinite(rep.iloc[:,1:].to_numpy()).all()
        if r.cohort=='deg':
            b=np.load(out/'balanced_expression.npz');assert np.array_equal(b['gene'],pd.read_csv(WORK/'inputs/deg/genes.csv').gene.astype(str).to_numpy());assert np.isfinite(b['expression']).all()
            de=pd.read_csv(out/'differential_expression.csv.gz');assert len(de)==5*r.n_genes;assert de[['gene','Cell_type']].duplicated().sum()==0
        rows.append(dict(job_index=int(r.job_index),cohort=r.cohort,view_id=r.view_id,epochs=a['epochs'],hit_epoch_cap=a['epochs']>=400,validated=True))
    name='pilot' if pilot else 'full'
    pd.DataFrame(rows).to_csv(WORK/f'manifests/{name}_validation.csv',index=False)
    if not pilot:
        for stem in ('figure3_scvi_companion','workflow_comparison','all_metric_curves'):
            for suffix in ('.png','.pdf'):
                p=WORK/'04_final_figures'/f'{stem}{suffix}';assert p.exists() and p.stat().st_size>1000
        metrics=pd.read_csv(WORK/'03_metric_relationship/all_metrics.csv.gz');assert metrics.task.nunique()==5
        assert np.isfinite(metrics.value).all(),'Undefined task metrics: investigate rather than fill'
        # Verify the original Figure 3 source files were not modified.
        for item in json.loads((WORK/'manifests/original_source_hashes.json').read_text()):assert sha(BASE/item['path'])==item['sha256'],item['path']
    (WORK/f'manifests/{name.upper()}_VALIDATED').write_text('validated; final visual review still required\n')
    print(name,'validated',len(rows),'models',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');a=p.parse_args();main(a.pilot)
