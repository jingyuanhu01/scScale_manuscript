#!/usr/bin/env python3
"""03 — Run one of the manuscript's 30 methods on one sampled matrix."""
from pathlib import Path
import argparse,sys,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from upstream_common import HERE,workspace,invoke,BENCH,COMBAT
methods=[r['method'] for r in csv.DictReader((HERE/'inputs/methods.tsv').open(),delimiter='\t')]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('dataset',choices=['dogma','combat','combat-fixed-batch'])
p.add_argument('--method',choices=methods,required=True)
p.add_argument('--index',type=int,required=True)
p.add_argument('--workspace',type=Path,required=True)
p.add_argument('--python',default=sys.executable,help='Python in the method-specific environment')
p.add_argument('--dry-run',action='store_true')
p.add_argument('--overwrite',action='store_true')
a,extra=p.parse_known_args();root=workspace(a.workspace)
limit={'dogma':46,'combat':110,'combat-fixed-batch':500}[a.dataset]
if not 0<=a.index<limit:p.error('Index outside the experiment design.')
if a.dataset=='combat-fixed-batch':
    if a.method!='pca':p.error('Figure 2F uses PCA only.')
    prefix=root/COMBAT/'outputs/05_fixed_batch_cell_curves/02_representations'/f'view_{a.index:03d}'
    command=[a.python,root/COMBAT/'fixed_batch_curve_pipeline/02_export_pca_adt.py','--manifest-index',a.index,'--prefix',prefix]
elif a.method in ['scgpt','geneformer','scimilarity']:
    command=[a.python,root/BENCH/'scripts/run_original_foundation.py','--dataset',a.dataset,'--method',a.method,'--manifest-index',a.index]
else:
    routes={**dict.fromkeys(['uce','scfoundation'],'06_run_classic_foundation.py'),**dict.fromkeys(['cellplm','nicheformer'],'07_run_python_foundation.py'),**dict.fromkeys(['state','scprint2','transcriptformer'],'08_run_cli_foundation.py'),**dict.fromkeys(['glmpca','scdha'],'09_run_r_representation.py'),**dict.fromkeys(['dca','scscope','saucie','graph_sc','concerto'],'10_run_legacy_representation.py')}
    script=root/BENCH/'scripts'/routes.get(a.method,'03_run_representation.py') if a.dataset=='dogma' else root/COMBAT/'representation_pipeline/10_run_expanded_representation.py'
    command=[a.python,script,'--method',a.method,'--manifest-index',a.index]
if a.overwrite:
    if a.dataset=='combat-fixed-batch':p.error('The archived Figure 2F exporter overwrites its specified prefix; omit --overwrite.')
    command+=['--overwrite']
# Preserve overrides from the manuscript launchers, not just parser defaults.
launch_batch_sizes={'cellplm':32,'nicheformer':32,'state':64,'scprint2':16,'transcriptformer':32}
if a.method in launch_batch_sizes and not any(x=='--batch-size' or x.startswith('--batch-size=') for x in extra):
    command+=['--batch-size',launch_batch_sizes[a.method]]
env_updates={'CUDA_VISIBLE_DEVICES':'','TF_CPP_MIN_LOG_LEVEL':'2'} if a.method in ['dca','scscope','saucie','graph_sc','concerto'] else {}
invoke(command+extra,root,a.dry_run,env_updates)
