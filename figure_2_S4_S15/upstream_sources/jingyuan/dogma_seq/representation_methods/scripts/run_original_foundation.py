#!/usr/bin/env python3
"""Use the original foundation implementations with the selected dataset's I/O."""
import argparse,importlib.util,os,runpy,sys
from pathlib import Path
p=argparse.ArgumentParser(add_help=False);p.add_argument('--dataset',choices=['dogma','combat'],required=True);p.add_argument('--method',choices=['scgpt','geneformer','scimilarity'],required=True)
a,rest=p.parse_known_args()
root=Path(os.environ['SCSCALE_PROJECT']);pretrained=root/'jingyuan/dogma_seq/pretrained_encoders'
path=pretrained/'02_common.py' if a.dataset=='dogma' else root/'jingyuan/combat_batch_scaling/representation_pipeline/02_common.py'
spec=importlib.util.spec_from_file_location('02_common',path);common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common);sys.modules['02_common']=common
if a.dataset=='dogma':
    import pandas as pd
    import anndata as ad
    bank=root/'jingyuan/dogma_seq/representation_methods/outputs/01_raw_count_matrices'
    def load(index):
        table=pd.read_csv(bank/'raw_count_manifest.csv');row=table.iloc[index]
        if int(row.manifest_index)!=index:raise ValueError('Manifest index mismatch')
        raw=ad.read_h5ad(row.matrix_file)
        if raw.shape!=(int(row.n_cells),int(row.n_genes)):raise ValueError('Input shape mismatch')
        return row,raw
    common.load_input=load
    common.OUTPUT_DIR=root/'jingyuan/dogma_seq/representation_methods/outputs/representations'
else:
    common.OUTPUT_DIR=root/'jingyuan/combat_batch_scaling/outputs/06_harmonized_batch_panel/representations'
script=pretrained/{'scgpt':'02c_scgpt.py','geneformer':'02d_geneformer.py','scimilarity':'02e_scimilarity.py'}[a.method]
sys.argv=[str(script),*rest];runpy.run_path(str(script),run_name='__main__')
