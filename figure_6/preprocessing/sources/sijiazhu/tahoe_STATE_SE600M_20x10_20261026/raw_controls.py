"""Native full-transcriptome counts for frozen control UIDs only."""
import json
import sys
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from scipy import sparse
from common import ROOT,OLD,save,sha,verify


def extract(index):
    if (ROOT/'PROTOCOL.json').exists():verify()
    else:
        frozen=json.loads((ROOT/'EXTRACTION_FROZEN.json').read_text())
        assert sha(__file__)==frozen['script_sha256']
        assert sha(ROOT/'plan/SE_CONTROL_UIDS.parquet')==frozen['control_UIDs_sha256']
    out=ROOT/'raw_controls';done=out/f'part{index:02d}.json'
    if done.exists():return
    c=pd.read_parquet(ROOT/'plan/SE_CONTROL_UIDS.parquet');keys=c.set_index('cell_uid')[['group_id','order','tscp_count']].to_dict('index')
    genes=pd.read_csv(ROOT/'data/SE_GENE_VOCABULARY.csv');tokens=genes.token_id.to_numpy(int)
    lut=np.full(tokens.max()+1,-1,np.int32);lut[tokens]=np.arange(len(tokens))
    filt=(ds.field('plate')=='plate6')&ds.field('sample').isin(c['sample'].unique().tolist())&ds.field('cell_line_id').isin(c.cell_line.unique().tolist())
    entries=json.loads((ROOT/'plan/RAW_CONTROL_SOURCE_SHARDS.json').read_text())[index::16]
    mats=[];meta=[]
    for k,entry in enumerate(entries):
        t=ds.dataset(entry['path'],format='parquet').to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=filt)
        if not len(t):continue
        m=t.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pydict()
        uid=['|'.join(x) for x in zip(m['plate'],m['sample'],m['BARCODE_SUB_LIB_ID'],m['cell_line_id'])]
        ix=[i for i,u in enumerate(uid) if u in keys]
        if not ix:continue
        uid=[uid[i] for i in ix];t=t.take(pa.array(ix,type=pa.int64()))
        ga=t['genes'].combine_chunks();va=t['expressions'].combine_chunks();off=ga.offsets.to_numpy().astype(np.int64)
        assert np.array_equal(off,va.offsets.to_numpy())
        gt=ga.values.to_numpy();v=va.values.to_numpy();assert np.all(gt[off[:-1]]==1) and np.all(v[off[:-1]]==-2)
        bio=np.ones(len(v),bool);bio[off[:-1]]=False;rr=np.repeat(np.arange(len(uid)),np.diff(off))
        full=np.bincount(rr[bio],weights=v[bio],minlength=len(uid)).astype(np.int64)
        assert np.array_equal(full,[keys[u]['tscp_count'] for u in uid])
        keep=bio&(v>0);assert gt[keep].max()<len(lut) and np.all(lut[gt[keep]]>=0)
        x=sparse.csr_matrix((np.rint(v[keep]).astype(np.int32),(rr[keep],lut[gt[keep]])),shape=(len(uid),len(genes)))
        assert np.array_equal(np.asarray(x.sum(1)).ravel(),full)
        mats.append(x);meta.extend(dict(cell_uid=u,group_id=keys[u]['group_id'],order=keys[u]['order']) for u in uid)
        print('CONTROL_EXTRACT',index,k+1,len(entries),len(meta),flush=True)
    assert mats,'No controls found; inspect shard filtering'
    x=sparse.vstack(mats,format='csr');m=pd.DataFrame(meta);assert m.cell_uid.is_unique
    sparse.save_npz(out/f'part{index:02d}.npz',x);m.to_parquet(out/f'part{index:02d}.parquet',index=False)
    save(done,dict(rows=len(m),sha256=sha(out/f'part{index:02d}.npz'),native_full_transcriptome=True,treated_expression_read=False))


def assemble():
    out=ROOT/'raw_controls';assert len(list(out.glob('part*.json')))==16
    x=sparse.vstack([sparse.load_npz(out/f'part{i:02d}.npz') for i in range(16)],format='csr')
    m=pd.concat([pd.read_parquet(out/f'part{i:02d}.parquet') for i in range(16)],ignore_index=True)
    expected=pd.read_parquet(ROOT/'plan/SE_CONTROL_UIDS.parquet');assert len(m)==20000 and m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
    for gid,c in m.groupby('group_id'):
        c=c.sort_values('order');assert c.order.tolist()==list(range(1000))
        sparse.save_npz(out/f'g{gid}.npz',x[c.index.to_numpy()])
    save(ROOT/'RAW_CONTROLS_READY.json',dict(status='PASS_NATIVE_CONTROL_COUNTS',cells=20000,genes=x.shape[1],full_UMI_checked=True,treated_expression_read=False))


if __name__=='__main__':
    assemble() if sys.argv[1]=='assemble' else extract(int(sys.argv[1]))
