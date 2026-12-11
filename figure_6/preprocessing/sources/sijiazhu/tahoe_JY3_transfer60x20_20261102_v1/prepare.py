"""Response-blind nested panel and native-count preparation, preserving JY3 assets."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse

H=Path(__file__).resolve().parent
BASE=H.parent/'tahoe_JY3_adoption_20261102_v1'
MAIN=H.parent/'tahoe_JY3_large40x20_20261102_v1'
OLD=(H.parent/'tahoe_JY3_pilot_coverage_20261102_v1/runtime').resolve()
R=Path('/n/netscratch/rongma_lab/Lab/sijiazhu/tahoe_JY3_transfer60x20_20261102_v1')
CACHE=Path('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_full_150x5_20261028')
DATA=Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
MOLECULES=Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_full_panel_20drug_10line_20261026')


def sha(p):
    v=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):v.update(b)
    return v.hexdigest()


def save(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    q=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    q.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');os.replace(q,p)


def prepare():
    R.mkdir(exist_ok=True,parents=True)
    for n in ['normalized','orders','logs','runs','numba']:(R/n).mkdir(exist_ok=True)
    if not (H/'runtime').exists():(H/'runtime').symlink_to(R,target_is_directory=True)
    assert (H/'runtime').resolve()==R
    if (R/'PREPARED.json').exists():return
    old=pd.read_csv(OLD/'conditions.csv').sort_values('pair_id')
    assert len(old)==800 and old.pilot.sum()==144
    line_names=old.sort_values('line_index').drop_duplicates('line_index').cell_name.tolist()
    drug_names=old.sort_values('drug_index').drop_duplicates('drug_index').drug.tolist()
    full=pd.read_csv(CACHE/'groups.csv')
    q=full[full.plate.eq('plate6')&full.kind.eq('treated')&full.n_agents.eq(1)&full.cell_name.isin(line_names)].copy()
    n=q.groupby('drug').agg(lines=('cell_name','nunique'),minimum_cells=('n_cells','min'))
    names=n.index[n.lines.eq(20)&n.minimum_cells.ge(1000)].tolist()
    assert set(drug_names)<=set(names)
    sys.path.insert(0,str(MOLECULES/'bank/pythonlibs'))
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    meta=pd.read_csv(MOLECULES/'drugs.csv')
    lookup={str(r.drug).strip().casefold():r.canonical_smiles for r in meta.itertuples()}
    gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    fp={}
    for name in names:
        text=lookup.get(name.strip().casefold())
        if not isinstance(text,str):continue
        mol=Chem.MolFromSmiles(text)
        if mol is None:continue
        a=np.zeros(2048);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol),a);fp[name]=a
    assert set(drug_names)<=set(fp)
    basis=np.load('/n/netscratch/rongma_lab/Lab/jingyuan/tahoe_STATE_combined_18x4_20261030/chemical_svd.npy')
    original=np.load(OLD/'chemical.npy')[:40]
    z=np.stack([fp[d] for d in drug_names])@basis.T;z/=np.linalg.norm(z,axis=1,keepdims=True)
    assert np.array_equal(z.astype(np.float32),original)
    chosen=drug_names.copy();trace=[]
    while len(chosen)<60:
        scored=[]
        for name in sorted(set(fp)-set(chosen)):
            x=fp[name];similarity=[float((x*y).sum()/max(((x+y)>0).sum(),1)) for y in (fp[a] for a in chosen)]
            distance=1-max(similarity)
            scored.append((distance,name))
        distance,name=sorted(scored,key=lambda a:(-a[0],a[1]))[0]
        chosen.append(name);trace.append(dict(drug=name,minimum_Tanimoto_distance=distance))
    new_names=chosen[40:]
    rows=[]
    for k,name in enumerate(new_names,40):
        for li,line in enumerate(line_names):
            source=q[q.drug.eq(name)&q.cell_name.eq(line)];assert len(source)==1
            s=source.iloc[0]
            rows.append(dict(pair_id=800+(k-40)*20+li,cell_name=line,cell_line=s.cell_line,
                drug=name,pilot=False,role='A',source_group=int(s.group_id),line_index=li,
                drug_index=k,eligible=True,sample=s['sample'],plate='plate6',dose=float(s.dose),unit=s.unit))
    new=pd.DataFrame(rows)
    t=pd.concat([old,new],ignore_index=True);assert len(t)==1200
    t.to_csv(R/'conditions.csv',index=False)
    new.to_csv(R/'new_conditions.csv',index=False)
    a=np.stack([fp[d] for d in new_names])@basis.T;a/=np.linalg.norm(a,axis=1,keepdims=True)
    np.save(R/'chemical.npy',np.concatenate([original,a.astype(np.float32)]))
    np.save(R/'chemical_svd.npy',basis)
    for name in ['genes.csv','shards.json','source_pipeline.py']:shutil.copy2(MAIN/'runtime'/name,R/name)
    for name in ['controls_SE.npy','controls_expression.npy']:
        p=R/name
        if not p.exists():p.symlink_to(OLD/name)
    for j in range(800):
        for folder,suffix in [('normalized','.npy'),('orders','.parquet')]:
            p=R/folder/f'p{j:03d}{suffix}'
            if not p.exists():p.symlink_to(OLD/folder/p.name)
    save(R/'config.json',dict(extract_chunks=16))
    # Selection is frozen before reading any new treated expression or predictions.
    save(R/'PANEL_SELECTION.json',dict(panel='60drugs x original20lines, plate6',
        selection='Retain original40 drugs; add20 by deterministic max-min Morgan Tanimoto structure coverage among full20line single-agent >=1000-cell metadata candidates; alphabetical ties',
        eligible_drugs=len(fp),drug_names=chosen,line_names=line_names,trace=trace,
        old800_pairs_retained=True,selection_reads_treated_expression=False,
        original40_chemical_vectors_bitwise_unchanged=True,chemical_svd_sha256=sha(R/'chemical_svd.npy'),
        drug_metadata_sha256=sha(MOLECULES/'drugs.csv'),old_conditions_sha256=sha(OLD/'conditions.csv'),
        timestamp=time.time()))
    # The legacy native bank identifies protected250 evaluation UIDs for each new pair.
    legacy=ds.dataset(CACHE/'cache/metadata.parquet',format='parquet').to_table(
        columns=['row','group_id','legacy_test','cell_role'],
        filter=ds.field('group_id').isin(new.source_group.tolist())&ds.field('cell_role').isin(['evaluation'])).to_pandas()
    assert legacy.groupby('group_id').size().eq(250).all() and len(legacy)==100000
    uid_table=pq.read_table(CACHE/'cache/uids.parquet',columns=['cell_uid'])
    legacy['cell_uid']=uid_table.take(pa.array(legacy.row.to_numpy())).column(0).to_pylist();del uid_table
    legacy=legacy.merge(new[['source_group','pair_id']],left_on='group_id',right_on='source_group',validate='many_to_one')
    # Fix test ordering without using expression.
    protected=legacy[['pair_id','cell_uid']].sort_values(['pair_id','cell_uid']).reset_index(drop=True)
    protected['test_row']=protected.groupby('pair_id').cumcount()
    protected.to_parquet(R/'new_heldout_uids.parquet',index=False)
    cells=ds.dataset(DATA/'metadata/obs_metadata.parquet',format='parquet').to_table(
        columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],
        filter=(ds.field('plate')=='plate6')&ds.field('sample').isin(new['sample'].unique().tolist())
        &ds.field('cell_name').isin(line_names)&(ds.field('pass_filter')=='full')).to_pandas()
    for key in ['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID']:cells[key]=cells[key].astype(str)
    cells=cells.merge(new[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one')
    cells['group_id']=cells.pair_id
    cells['cell_uid']=cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].agg('|'.join,axis=1)
    assert cells.cell_uid.is_unique and set(protected.cell_uid)<=set(cells.cell_uid)
    cells=cells.sort_values(['pair_id','cell_uid']).reset_index(drop=True)
    cells['group_cell_index']=cells.groupby('pair_id').cumcount()
    cells.to_parquet(R/'cells.parquet',index=False)
    held=pd.concat([pd.read_parquet(MAIN/'runtime/heldout_uids.parquet'),protected[['pair_id','cell_uid']]],ignore_index=True)
    assert len(held)==300000 and held.cell_uid.is_unique
    held.to_parquet(R/'heldout_uids.parquet',index=False)
    save(R/'PREPARED.json',dict(status='METADATA_AND_UID_READY_NATIVE_EXTRACTION_NEXT',
        combinations=1200,new_combinations=400,original_pilot_pairs=144,pilot_cells=18000,
        new_native_cells=len(cells),heldout_cells=len(held),source_and_original_results_read_only=True,
        original40_vectors_bitwise_preserved=True,conditions_sha256=sha(R/'conditions.csv'),
        cell_manifest_sha256=sha(R/'cells.parquet')))
    shutil.copy2(R/'PANEL_SELECTION.json',H/'PANEL_SELECTION.json')
    print((R/'PREPARED.json').read_text(),flush=True)


def extract(i):
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    namespace={}
    exec((R/'source_pipeline.py').read_text().split('p=argparse.ArgumentParser')[0],namespace)
    namespace['W']=R;namespace['extract'](i)


def build():
    parts=[];metadata=[]
    for i in range(16):
        receipt=json.loads((R/'extracted'/f'chunk_{i:02d}.json').read_text())
        if receipt['cells']:
            parts.append(sparse.load_npz(R/'extracted'/f'chunk_{i:02d}_counts.npz'))
            metadata.append(pd.read_parquet(R/'extracted'/f'chunk_{i:02d}_cells.parquet'))
    x=sparse.vstack(parts,format='csr');del parts
    m=pd.concat(metadata,ignore_index=True);del metadata
    expected=pd.read_parquet(R/'cells.parquet')
    assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
    testmap=pd.read_parquet(R/'new_heldout_uids.parquet')
    t=pd.read_csv(R/'conditions.csv').set_index('pair_id')
    test=np.lib.format.open_memmap(R/'test.npy',mode='w+',dtype=np.float32,shape=(1200,250,1977))
    oldtest=np.load(OLD/'test.npy',mmap_mode='r')
    for j in range(800):test[j]=oldtest[j]
    groups=pd.read_csv(OLD/'groups.csv').to_dict('records');receipts=[]
    for j in range(800,1200):
        ix=m.index[m.group_id.eq(j)].to_numpy();ix=ix[np.argsort(m.loc[ix,'group_cell_index'].values)]
        full=m.loc[ix,'full_umi'].to_numpy()
        # Fixed target depth; rate uses metadata, never response quality.
        rate=min(1.,1000/float(np.median(full)))
        arr=np.random.default_rng(202611010000+j).binomial(x[ix].toarray().astype(np.int64),rate)
        arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32)
        uid=m.loc[ix,'cell_uid'].to_numpy();look={u:k for k,u in enumerate(uid)}
        protected=testmap[testmap.pair_id.eq(j)].sort_values('test_row')
        test[j]=arr[[look[u] for u in protected.cell_uid]]
        remain=np.flatnonzero(~np.isin(uid,protected.cell_uid.to_numpy()))
        remain=remain[np.random.default_rng(202611020000+j).permutation(len(remain))]
        # Independent development reserve is never acquired or used as benchmark truth.
        val=remain[:250];train=remain[250:];assert len(train)>=500
        np.save(R/'normalized'/f'p{j:03d}.npy',arr[train])
        order=pd.DataFrame(dict(cell_uid=np.r_[uid[val],uid[train]],
            role=['development_reserve']*250+['training']*len(train),
            array_row=np.r_[np.arange(250),np.arange(len(train))]))
        order.to_parquet(R/'orders'/f'p{j:03d}.parquet',index=False)
        record=t.loc[j].to_dict();record.update(pair_id=j,group_id=j,training_cells=len(train))
        groups.append(record);receipts.append(dict(pair_id=j,training_cells=len(train),development_cells=250,
            heldout_cells=250,thinning_rate=rate,full_UMI_metadata_median=float(np.median(full))))
        print('BUILD',j,len(train),flush=True)
    test.flush();del test
    g=pd.DataFrame(groups).sort_values('pair_id');assert len(g)==1200
    g.to_csv(R/'groups.csv',index=False)
    held=set(pd.read_parquet(R/'heldout_uids.parquet').cell_uid)
    train=set();reserve=set()
    for j in range(1200):
        a=np.load(R/'normalized'/f'p{j:03d}.npy',mmap_mode='r')
        order=pd.read_parquet(R/'orders'/f'p{j:03d}.parquet');tr=order[order.role.eq('training')];va=order[~order.role.eq('training')]
        assert len(a)==len(tr) and a.shape[1]==1977 and np.isfinite(a).all()
        assert np.array_equal(tr.array_row.to_numpy(),np.arange(len(a)))
        names=set(tr.cell_uid);v=set(va.cell_uid)
        assert names.isdisjoint(held) and names.isdisjoint(train) and names.isdisjoint(v)
        assert v.isdisjoint(held) and v.isdisjoint(reserve)
        train.update(names);reserve.update(v)
    assert train.isdisjoint(reserve)
    assert int(g.training_cells.sum())==len(train)
    ready=dict(status='PASS_NATIVE_NESTED1200_DATA',combinations=1200,training_cells=len(train),
        heldout_cells=len(held),reserve_cells=len(reserve),train_test_reserve_disjoint=True,
        pilot_cells=18000,pilot_pairs=144,original800_arrays_and_UIDs_unchanged=True,
        original40_chemical_vectors_bitwise_unchanged=True,chemical_svd_projection_reused=True,
        new_normalization='binomial native panel counts to metadata median1000 full UMI; panel-library10000 log1p',
        all1200_conditions_retained=True,scientific_selection_reads_evaluation=False,
        remaining_full250_batches=int(((g.training_cells-np.where(g.pilot,125,0))//250).sum()),
        receipts=receipts,conditions_sha256=sha(R/'conditions.csv'))
    save(R/'DATA_READY.json',ready);save(H/'DATA_READY.json',ready)
    print(json.dumps({k:v for k,v in ready.items() if k!='receipts'}),flush=True)


def all_stages():
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    prepare()
    def launch(i):
        with (R/'logs'/f'extract_{i:02d}.log').open('a') as log:
            r=subprocess.run([sys.executable,'-u',str(H/'prepare.py'),'extract',str(i)],stdout=log,stderr=subprocess.STDOUT)
        assert r.returncode==0,('extraction failed',i,r.returncode)
    if not (R/'DATA_READY.json').exists():
        with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(launch,range(16)))
        build()


if __name__=='__main__':
    stage=sys.argv[1] if len(sys.argv)>1 else 'all'
    if stage=='extract':extract(int(sys.argv[2]))
    elif stage=='build':build()
    elif stage=='prepare':prepare()
    elif stage=='all':all_stages()
    else:raise ValueError(stage)
