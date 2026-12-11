#!/usr/bin/env python
"""Reuse the fitted UMI/cell panel's runners on the saved COMBAT RNA bank."""
import argparse
import importlib.util
import json
import inspect
from pathlib import Path
import os
import sys

PROJECT = Path(os.environ["SCSCALE_PROJECT"])
WORK = PROJECT / 'jingyuan/combat_batch_scaling'
RUN = WORK / 'outputs/02_fixed10k_representation_bank'
OUTPUT = WORK / 'outputs/06_harmonized_batch_panel'
REFERENCE = PROJECT / 'jingyuan/dogma_seq/representation_benchmark_v2'
RUNNERS = {
    **dict.fromkeys(['pca', 'umap', 'scvi', 'factor_analysis', 'ica', 'nmf', 'tsne', 'phate', 'diffusion_maps', 'spectral_embedding', 'autoencoder', 'simclr', 'ldvae'], '03_run_representation.py'),
    **dict.fromkeys(['uce', 'scfoundation'], '06_run_classic_foundation.py'),
    **dict.fromkeys(['cellplm', 'nicheformer'], '07_run_python_foundation.py'),
    **dict.fromkeys(['state', 'scprint2', 'transcriptformer'], '08_run_cli_foundation.py'),
    **dict.fromkeys(['glmpca', 'scdha'], '09_run_r_representation.py'),
    **dict.fromkeys(['dca', 'scscope', 'saucie', 'graph_sc', 'concerto'], '10_run_legacy_representation.py'),
}

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--method', required=True, choices=sorted(RUNNERS))
    parser.add_argument('--manifest-index', type=int, required=True)
    args, _ = parser.parse_known_args()
    import anndata as ad
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(REFERENCE / 'src'))
    from dogma_repr import io
    from dogma_repr import representations

    table = pd.read_csv(RUN / '01_sampling_matrices/01_sampling_manifest.tsv', sep='\t')
    row = table.iloc[args.manifest_index].copy()
    assert int(row['manifest_index']) == args.manifest_index
    output = OUTPUT / 'representations' / args.method / f'{row.view_id}.npz'
    if output.exists() and '--overwrite' not in sys.argv:
        metadata = representations.validate_representation_file(output)
        assert metadata['method'] == args.method and metadata['sample_id'] == row.view_id
        print(f'SKIP validated existing {output}', flush=True)
        return
    state = {}

    def load_combat_matrix(manifest_index, manifest_path=None):
        assert manifest_index == args.manifest_index
        raw = ad.read_h5ad(row['matrix_file'])
        assert raw.shape == (10000, 20615)
        io.validate_raw_counts(raw)
        # Remove all phenotype, donor, and target columns before method execution.
        print(f'COMBAT input: {row.view_id}; shape={raw.shape}; participants={row.n_participants}', flush=True)
        state['cells'] = raw.obs_names.to_numpy(dtype=str)
        raw.obs = pd.DataFrame(index=raw.obs_names.copy())
        raw.obsm.clear()
        raw.uns.clear()
        state['sha256'] = io.file_sha256(Path(row['matrix_file']))
        adapted = row.copy()
        adapted['matrix_content_sha256'] = state['sha256']
        return adapted, raw

    original_save = representations.save_representation
    def save_combat(path, latent, cells, metadata):
        cells = np.asarray(cells, dtype=str)
        if not set(cells).issubset(set(state['cells'])):
            raise ValueError('Output includes cells outside this sampled view')
        metadata.pop('rho', None)
        metadata.pop('input_matrix_content_sha256', None)
        metadata.update(
            dataset='COMBAT', view_id=str(row.view_id), n_participants=int(row.n_participants),
            total_cells=10000, n_retained_cells=len(cells),
            input_matrix_file_sha256=state['sha256'],
            shared_runner=str(REFERENCE / 'scripts' / RUNNERS[args.method]),
            shared_runner_sha256=io.file_sha256(REFERENCE / 'scripts' / RUNNERS[args.method]),
            batch_labels_used=False, target_modalities_used=False, labels_used=False,
        )
        return original_save(path, latent, cells, metadata)

    # Patch dataset I/O before importing adapters; method code stays unchanged.
    io.load_raw_matrix = load_combat_matrix
    # Package __init__ imports adapters eagerly; replace its cached binding too.
    from dogma_repr import adapters
    adapters.load_raw_matrix = load_combat_matrix
    io.REPRESENTATION_DIR = OUTPUT / 'representations'
    representations.save_representation = save_combat
    source = REFERENCE / 'scripts' / RUNNERS[args.method]
    spec = importlib.util.spec_from_file_location('combat_shared_runner', source)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    if args.method == 'transcriptformer':
        # COMBAT uses 10x 5-prime CITE-seq, not DOGMA multiome.
        function_source = inspect.getsource(runner.transcriptformer)
        assert function_source.count('"10x multiome"') == 2
        function_source = function_source.replace('"10x multiome"', repr("10x 5' transcription profiling"))
        exec(compile(function_source, str(source) + ':COMBAT-assay', 'exec'), runner.__dict__)
    runner.main()

if __name__ == '__main__':
    main()
