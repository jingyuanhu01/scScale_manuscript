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
MAIN=Path('/n/holylabs/rongma_lab/Lab/sijiazhu/scinfodesign/code/tahoe_JY3_transfer60x20_20261102_v1')
OLD=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_20x80_seed0_20261117/source')
R=Path('/n/netscratch/rongma_lab/Lab/jingyuan/acquisition_panelB_20x80_seed0_20261117/source')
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
    if (R/'PREPARED.json').exists():return
    selection=json.loads((H/'PANEL_SELECTION.json').read_text());control_audit=json.loads((H/'NEW_CONTROLS_VERIFIED.json').read_text())
    old=pd.read_csv(OLD/'conditions.csv').sort_values('pair_id');assert len(old)==1600
    ln=old.sort_values('line_index').drop_duplicates('line_index').cell_name.tolist();dn=old.sort_values('drug_index').drop_duplicates('drug_index').drug.tolist()
    newln=ln.copy();newdn=dn.copy()
    for idx,name in zip([i for i,l in enumerate(ln) if l in selection['removed_lines']],selection['new_lines']):newln[idx]=name
    for idx,name in zip([i for i,d in enumerate(dn) if d in selection['removed_drugs']],selection['new_drugs']):newdn[idx]=name
    assert set(newln)==set(selection['line_names']) and set(newdn)==set(selection['drug_names'])
    meta=pd.read_csv(H/'selected_metadata.csv');rows=[]
    for rec in old.to_dict('records'):
        line=newln[rec['line_index']];drug=newdn[rec['drug_index']];q=meta[(meta.cell_name==line)&(meta.drug==drug)];assert len(q)==1
        z=q.iloc[0];changed=line!=rec['cell_name'] or drug!=rec['drug'];assert not (rec['pilot'] and changed)
        rec.update(cell_name=line,cell_line=z.cell_line,drug=drug,sample=z['sample'],plate='plate6',dose=float(z.dose),unit=z.unit,changed_identity=changed)
        rows.append(rec)
    t=pd.DataFrame(rows);t.to_csv(R/'conditions.csv',index=False);t.to_csv(H/'conditions.csv',index=False);new=t[t.changed_identity];new.to_csv(R/'new_conditions.csv',index=False)
    sys.path.insert(0,str(MOLECULES/'bank/pythonlibs'))
    from rdkit import Chem,DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    dm=pd.read_csv(MOLECULES/'drugs.csv');lookup={str(r.drug).strip().casefold():r.canonical_smiles for r in dm.itertuples()};gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    basis=np.load(OLD/'chemical_svd.npy');chem=np.load(OLD/'chemical.npy').copy()
    for k,name in enumerate(newdn):
        if name==dn[k]:continue
        fp=np.zeros(2048);DataStructs.ConvertToNumpyArray(gen.GetFingerprint(Chem.MolFromSmiles(lookup[name.strip().casefold()])),fp);v=fp@basis.T;chem[k]=(v/np.linalg.norm(v)).astype(np.float32)
    np.save(R/'chemical.npy',chem);np.save(R/'chemical_svd.npy',basis)
    ctrl=np.load(OLD/'controls_expression.npy').copy();se=np.load(OLD/'controls_SE.npy').copy()
    for k,line in enumerate(newln):
        if line==ln[k]:continue
        gid=control_audit[line]['group_id'];ctrl[k]=np.load(R.parent/'new_controls'/('g%d_expression.npy'%gid));se[k]=np.load(R.parent/'new_controls'/('g%d_SE.npy'%gid))
    np.save(R/'controls_expression.npy',ctrl);np.save(R/'controls_SE.npy',se)
    for n in ['genes.csv','shards.json','source_pipeline.py']:shutil.copy2(OLD/n,R/n)
    assert np.array_equal(pd.read_csv(R/'genes.csv').token_id,pd.read_csv(MOLECULES/'genes.csv').token_id)
    for j in t.loc[~t.changed_identity,'pair_id']:
        for folder,suffix in [('normalized','.npy'),('orders','.parquet')]:
            p=R/folder/f'p{j:03d}{suffix}'
            if not p.exists():p.symlink_to(OLD/folder/p.name)
    save(R/'config.json',dict(extract_chunks=16));save(R/'PANEL_SELECTION.json',selection)
    cells=ds.dataset(DATA/'metadata/obs_metadata.parquet',format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],filter=(ds.field('plate')=='plate6')&ds.field('sample').isin(new['sample'].unique().tolist())&ds.field('cell_name').isin(newln)&(ds.field('pass_filter')=='full')).to_pandas()
    for key in ['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID']:cells[key]=cells[key].astype(str)
    cells=cells.merge(new[['plate','sample','cell_name','cell_line','pair_id']],on=['plate','sample','cell_name','cell_line'],validate='many_to_one');cells['group_id']=cells.pair_id;cells['cell_uid']=cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].agg('|'.join,axis=1);assert cells.cell_uid.is_unique
    protected=[]
    for j,g in cells.groupby('pair_id'):
        g=g.sort_values('cell_uid');assert len(g)>=750;ix=np.random.default_rng(202611180000+int(j)).choice(len(g),250,replace=False);v=g.iloc[ix][['pair_id','cell_uid']].sort_values('cell_uid').copy();v['test_row']=np.arange(250);protected.append(v)
    protected=pd.concat(protected,ignore_index=True);protected.to_parquet(R/'new_heldout_uids.parquet',index=False)
    cells=cells.sort_values(['pair_id','cell_uid']).reset_index(drop=True);cells['group_cell_index']=cells.groupby('pair_id').cumcount();cells.to_parquet(R/'cells.parquet',index=False)
    oldheld=pd.read_parquet(OLD/'heldout_uids.parquet');oldheld=oldheld[oldheld.pair_id.isin(t.loc[~t.changed_identity,'pair_id'])];held=pd.concat([oldheld,protected[['pair_id','cell_uid']]],ignore_index=True);assert len(held)==400000 and held.cell_uid.is_unique;held.to_parquet(R/'heldout_uids.parquet',index=False)
    save(R/'PREPARED.json',dict(status='metadata_and_splits_fixed',combinations=1600,changed_pairs=len(new),retained_pairs=int((~t.changed_identity).sum()),new_native_cells=len(cells),holdout_cells=len(held),pilot_pairs_unchanged=144,pilot_cells=153338));print((R/'PREPARED.json').read_text(),flush=True)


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
            parts.append(sparse.load_npz(R/'extracted'/f'chunk_{i:02d}_counts.npz'));metadata.append(pd.read_parquet(R/'extracted'/f'chunk_{i:02d}_cells.parquet'))
    x=sparse.vstack(parts,format='csr');del parts;m=pd.concat(metadata,ignore_index=True);del metadata
    expected=pd.read_parquet(R/'cells.parquet');assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
    testmap=pd.read_parquet(R/'new_heldout_uids.parquet');t=pd.read_csv(R/'conditions.csv').set_index('pair_id')
    test=np.lib.format.open_memmap(R/'test.npy',mode='w+',dtype=np.float32,shape=(1600,250,1977));oldtest=np.load(OLD/'test.npy',mmap_mode='r');records=[]
    for j,row in t.iterrows():
        if not row.changed_identity:
            test[j]=oldtest[j];continue
        ix=m.index[m.group_id.eq(j)].to_numpy();ix=ix[np.argsort(m.loc[ix,'group_cell_index'].values)];full=m.loc[ix,'full_umi'].to_numpy();rate=min(1.,1000/float(np.median(full)))
        arr=np.random.default_rng(202611180000+j).binomial(x[ix].toarray().astype(np.int64),rate);arr=np.log1p(arr/np.maximum(arr.sum(1),1)[:,None]*10000).astype(np.float32)
        uid=m.loc[ix,'cell_uid'].to_numpy();look={u:k for k,u in enumerate(uid)};protected=testmap[testmap.pair_id.eq(j)].sort_values('test_row');test[j]=arr[[look[u] for u in protected.cell_uid]]
        remain=np.flatnonzero(~np.isin(uid,protected.cell_uid.to_numpy()));remain=remain[np.random.default_rng(202611190000+j).permutation(len(remain))];val=remain[:250];train=remain[250:];assert len(train)>=250
        np.save(R/'normalized'/f'p{j:03d}.npy',arr[train]);pd.DataFrame(dict(cell_uid=np.r_[uid[val],uid[train]],role=['development_reserve']*250+['training']*len(train),array_row=np.r_[np.arange(250),np.arange(len(train))])).to_parquet(R/'orders'/f'p{j:03d}.parquet',index=False)
        records.append(dict(pair_id=int(j),training_cells=len(train),development_cells=250,heldout_cells=250,thinning_rate=rate));print('BUILD',j,len(train),flush=True)
    test.flush();del test;held=set(pd.read_parquet(R/'heldout_uids.parquet').cell_uid);train=set();reserve=set()
    for j in range(1600):
        a=np.load(R/'normalized'/f'p{j:03d}.npy',mmap_mode='r');order=pd.read_parquet(R/'orders'/f'p{j:03d}.parquet');tr=order[order.role.eq('training')];va=order[~order.role.eq('training')];assert len(a)==len(tr) and a.shape[1]==1977 and np.isfinite(a).all();assert np.array_equal(tr.array_row.to_numpy(),np.arange(len(a)))
        names=set(tr.cell_uid);v=set(va.cell_uid);assert names.isdisjoint(held) and names.isdisjoint(train) and names.isdisjoint(v) and v.isdisjoint(held) and v.isdisjoint(reserve);train.update(names);reserve.update(v)
    assert train.isdisjoint(reserve)
    ready=dict(status='PASS_PANEL_B_DATA',combinations=1600,training_cells=len(train),heldout_cells=len(held),reserve_cells=len(reserve),train_test_reserve_disjoint=True,shared_pairs_arrays_and_splits_unchanged=True,pilot_unchanged=True,receipts=records)
    save(R/'DATA_READY.json',ready);save(H/'DATA_READY.json',ready);print(json.dumps({k:v for k,v in ready.items() if k!='receipts'}),flush=True)


def all_stages():
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    prepare()
    def launch(i):
        with (R/'logs'/f'extract_{i:02d}.log').open('a') as log:
            r=subprocess.run([sys.executable,'-u',str(H/'prepare_source.py'),'extract',str(i)],stdout=log,stderr=subprocess.STDOUT)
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
