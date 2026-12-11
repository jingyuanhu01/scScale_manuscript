"""Parallel, bounded-memory extraction of only paid pilot/control RNA."""
import argparse
import json
import time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from scipy import sparse
from common import ROOT, PREFLIGHT, save, sha, seed


def run(worker, workers):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    frozen = json.loads((ROOT / 'PILOT_METADATA_READY.json').read_text())
    path = ROOT / 'plan/PILOT_UIDS.parquet'
    assert sha(path) == frozen['UID_sha256']
    meta = pd.read_parquet(path)
    rows = meta.set_index('cell_uid')[['row', 'tscp_count', 'rho']].to_dict('index')
    genes = pd.read_csv(ROOT / 'data/SE_GENE_VOCABULARY.csv')
    tokens = genes.token_id.to_numpy(int)
    lut = np.full(tokens.max()+1, -1, np.int32)
    lut[tokens] = np.arange(len(tokens))
    output_genes = pd.read_csv(ROOT / 'data/OUTPUT_GENES.csv')
    token_index = {int(t): i for i, t in enumerate(tokens)}
    columns = [token_index[int(t)] for t in output_genes.token_id]
    entries = json.loads((ROOT / 'plan/SOURCE_SHARDS.json').read_text())
    filt = (ds.field('plate') == 'plate6') & ds.field('sample').isin(meta['sample'].unique().tolist()) & ds.field('cell_line_id').isin(meta.cell_line.unique().tolist())
    del meta
    all_parts = []
    started = time.monotonic()
    for index in range(worker, len(entries), workers):
        source = entries[index]['path']
        finished = ROOT / 'raw' / f'source{index:04d}.json'
        if finished.exists():
            all_parts.extend(json.loads(finished.read_text())['parts'])
            continue
        parts = []
        batches = ds.dataset(source, format='parquet').to_batches(
            columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],
            filter=filt, batch_size=4096)
        for batch_index, batch in enumerate(batches):
            table = pa.Table.from_batches([batch])
            md = table.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pydict()
            uids = ['|'.join(v) for v in zip(md['plate'],md['sample'],md['BARCODE_SUB_LIB_ID'],md['cell_line_id'])]
            ix = [j for j,u in enumerate(uids) if u in rows]
            if not ix:
                continue
            selected_uids = [uids[j] for j in ix]
            table = table.take(pa.array(ix, type=pa.int64()))
            ga, va = table['genes'].combine_chunks(), table['expressions'].combine_chunks()
            offsets = ga.offsets.to_numpy().astype(np.int64)
            assert np.array_equal(offsets, va.offsets.to_numpy())
            gt, value = ga.values.to_numpy(), va.values.to_numpy()
            assert (gt[offsets[:-1]] == 1).all() and (value[offsets[:-1]] == -2).all()
            bio = np.ones(len(value), bool); bio[offsets[:-1]] = False
            rr = np.repeat(np.arange(len(ix)), np.diff(offsets))
            totals = np.bincount(rr[bio],weights=value[bio],minlength=len(ix)).astype(np.int64)
            assert np.array_equal(totals,[rows[u]['tscp_count'] for u in selected_uids])
            take = bio & (value > 0)
            assert gt[take].max() < len(lut) and (lut[gt[take]] >= 0).all()
            assert np.allclose(value[take],np.rint(value[take]))
            raw = sparse.csr_matrix((np.rint(value[take]).astype(np.int32),(rr[take],lut[gt[take]])),shape=(len(ix),len(tokens)))
            assert np.array_equal(np.asarray(raw.sum(1)).ravel(),totals)
            panel = raw[:,columns].toarray().astype(np.int32)
            targets = np.zeros_like(panel,dtype=np.float32)
            for j,u in enumerate(selected_uids):
                rng=np.random.default_rng(seed('PANEL_UID_THIN',u))
                thinned=rng.binomial(panel[j],float(rows[u]['rho']))
                targets[j]=np.log1p(10000*thinned/max(int(thinned.sum()),1))
            name=f's{index:04d}-b{batch_index:04d}'
            chunk=ROOT/'raw'/name;chunk.mkdir(exist_ok=True)
            sparse.save_npz(chunk/'COUNTS.npz',raw)
            np.save(chunk/'GENE_TARGETS.npy',targets)
            frame=pd.DataFrame(dict(cell_uid=selected_uids,row=[rows[u]['row'] for u in selected_uids]))
            frame.to_parquet(chunk/'UIDS.parquet',index=False)
            save(chunk/'COMPLETE.json',dict(cells=len(ix),source=source,UID_sha256=sha(chunk/'UIDS.parquet'),
                raw_sha256=sha(chunk/'COUNTS.npz'),targets_sha256=sha(chunk/'GENE_TARGETS.npy'),
                manifest_sha256=frozen['UID_sha256'],CLS_removed=True,full_UMI_checked=True,
                formal_test_expression_read=False,unacquired_expression_read=False))
            parts.append(name)
        save(finished,dict(source=source,parts=parts))
        all_parts.extend(parts)
        print('SOURCE_DONE',worker,index,'parts',len(parts),flush=True)
    save(ROOT/'raw'/f'worker{worker:02d}.json',dict(worker=worker,workers=workers,parts=all_parts,seconds=time.monotonic()-started))


def audit(workers):
    meta_path=ROOT/'plan/PILOT_UIDS.parquet'
    meta=pd.read_parquet(meta_path,columns=['cell_uid','row'])
    manifest_digest=sha(meta_path)
    seen=np.zeros(len(meta),np.uint8)
    oldmeta=pd.read_parquet(PREFLIGHT/'plan/PROBE_UIDS.parquet').sort_values('row')
    oldtargets=np.load(PREFLIGHT/'data/GENE_TARGETS.npy',mmap_mode='r')
    oldrows=dict(zip(oldmeta.cell_uid,oldmeta.row))
    parity_cells=0
    parts=[]
    for worker in range(workers):
        r=json.loads((ROOT/'raw'/f'worker{worker:02d}.json').read_text())
        assert r['workers']==workers
        parts.extend(r['parts'])
    assert len(parts)==len(set(parts))
    for name in parts:
        chunk=ROOT/'raw'/name
        r=json.loads((chunk/'COMPLETE.json').read_text())
        assert sha(chunk/'UIDS.parquet')==r['UID_sha256']
        assert r['manifest_sha256']==manifest_digest
        frame=pd.read_parquet(chunk/'UIDS.parquet')
        ids=frame.row.to_numpy(int)
        assert np.array_equal(meta.iloc[ids].cell_uid.to_numpy(),frame.cell_uid.to_numpy())
        assert len(ids)==len(set(ids)) and not seen[ids].any()
        seen[ids]=1
        overlap=[(i,oldrows[u]) for i,u in enumerate(frame.cell_uid) if u in oldrows]
        if overlap:
            actual=np.load(chunk/'GENE_TARGETS.npy',mmap_mode='r')
            a,b=zip(*overlap)
            assert np.array_equal(actual[list(a)],oldtargets[list(b)]), 'Full/probe expression target mismatch'
            parity_cells+=len(overlap)
    assert seen.all() and len(meta)==2005739
    assert parity_cells==10693
    save(ROOT/'RAW_READY.json',dict(status='PASS_EXACT_FULL_PILOT_COUNTS',cells=len(meta),parts=sorted(parts),
        UID_sha256=sha(meta_path),probe_target_parity_cells=parity_cells,
        formal_test_expression_read=False,unacquired_expression_read=False))
    print('FULL_PILOT_RAW_READY',len(meta),len(parts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);p.add_argument('--cohort',type=int);p.add_argument('--workers',type=int,default=16);p.add_argument('--audit',action='store_true');a=p.parse_args()
    if a.audit:audit(a.workers)
    elif a.cohort is not None:
        ids=list(range(a.cohort,a.workers,3))
        with ProcessPoolExecutor(max_workers=len(ids),mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(run,i,a.workers) for i in ids]
            for future in futures:future.result()
    else:run(a.worker,a.workers)
