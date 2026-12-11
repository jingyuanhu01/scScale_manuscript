"""Match teammate preprocessing and verify every native expanded training UID."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
S = (HERE / 'runtime').resolve() / 'expansion20x20'
P = Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_pilot/expanded_20x20_20261025')


def main():
    cfg = json.loads((S / 'EXPANSION_PLAN.json').read_text())
    parts, metadata = [], []
    for i in range(cfg['extraction_chunks']):
        receipt = json.loads((S / 'extracted' / f'chunk_{i:02d}.json').read_text())
        if receipt['cells']:
            parts.append(sparse.load_npz(S / 'extracted' / f'chunk_{i:02d}_counts.npz'))
            metadata.append(pd.read_parquet(S / 'extracted' / f'chunk_{i:02d}_cells.parquet'))
    x = sparse.vstack(parts, format='csr')
    m = pd.concat(metadata, ignore_index=True)
    expected = pd.read_parquet(S / 'cells.parquet')
    assert m.cell_uid.is_unique and set(m.cell_uid) == set(expected.cell_uid)
    t = pd.read_csv(S / 'conditions.csv').set_index('pair_id')
    for j in cfg['missing_cache_ids']:
        ix = m.index[m.group_id.eq(j)].to_numpy()
        ix = ix[np.argsort(m.loc[ix, 'group_cell_index'].values)]
        source_group = int(t.loc[j, 'source_group'])
        original = pd.read_parquet(P / 'counts' / f'g{source_group:02d}_cells.parquet')
        rate = min(1., 1000 / float(np.median(original.full_umi)))
        arr = np.random.default_rng(202611010000+j).binomial(x[ix].toarray().astype(np.int64), rate)
        arr = np.log1p(arr / np.maximum(arr.sum(1), 1)[:, None] * 10000).astype(np.float32)
        perm = np.random.default_rng(202611020000+j).permutation(len(ix))
        np.save(S / 'normalized' / f'p{j:03d}.npy', arr[perm])
        pd.DataFrame(dict(cell_uid=m.loc[ix, 'cell_uid'].values[perm], role='training',
                          array_row=np.arange(len(ix)))).to_parquet(S / 'orders' / f'p{j:03d}.parquet', index=False)
    held = set(pd.read_parquet(S / 'heldout_uids.parquet').cell_uid)
    training, validation = set(), set()
    groups = pd.read_csv(S / 'groups.csv').set_index('pair_id')
    receipts = []
    for j in cfg['missing_cache_ids'] + sorted(set(range(400))-set(cfg['missing_cache_ids'])):
        a = np.load(S / 'normalized' / f'p{j:03d}.npy', mmap_mode='r')
        order = pd.read_parquet(S / 'orders' / f'p{j:03d}.parquet')
        u = order[order.role.eq('training')]
        v = order[order.role.eq('calibration_validation')]
        names, vnames = set(u.cell_uid), set(v.cell_uid)
        assert len(a) == len(u) == len(names) == int(groups.loc[j, 'training_cells'])
        assert a.shape[1] == 1977 and a.dtype == np.float32
        assert np.array_equal(u.array_row.to_numpy(), np.arange(len(a)))
        assert names.isdisjoint(held) and names.isdisjoint(training) and names.isdisjoint(vnames)
        assert vnames.isdisjoint(held)
        assert np.isfinite(a).all()
        training.update(names)
        validation.update(vnames)
        receipts.append(dict(pair_id=j, training_cells=len(a)))
    assert training.isdisjoint(validation)
    assert len(training) == cfg['training_cells'] == 952805
    assert len(held) == 100000 and len(validation) == 18000
    result = dict(status='PASS_NATIVE_20X20_DATA_AND_UID_BOUNDARIES', combinations=400,
        training_cells=len(training), benchmark_heldout_cells=len(held), calibration_validation_cells=len(validation),
        train_test_calibration_disjoint=True, native_cache_arrays=400,
        missing_arrays_completed=len(cfg['missing_cache_ids']), expanded_GPU_training_started=False,
        remaining_full_250_cell_batches=int(((groups.training_cells-np.where(groups.pilot,250,0))//250).sum()),
        receipts=sorted(receipts, key=lambda x:x['pair_id']))
    (S / 'DATA_READY.json').write_text(json.dumps(result, indent=2)+'\n')
    (HERE / 'EXPANSION_DATA_READY.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='receipts'}), flush=True)


if __name__ == '__main__':
    main()
