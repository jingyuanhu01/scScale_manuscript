"""Figure 4: immutable CPU preparation for the approved 12.8M/10k update."""
from pathlib import Path
import argparse, fcntl, hashlib, json, pickle, time
import numpy as np
import pandas as pd
import h5py
from scipy import sparse

B = Path('@ROOT@/work/figure4_12800k_10k_20261211')
W = Path('@ROOT@/storage/figure4_12800k_10k_20261211')
J = B.parent
ROOT = B.parents[1]
PRE = J/'pretraining_cell_scaling'
A = J/'geneformer_pretraining_alignment/assets'
D = W/'data'
SPLITS = {'train':8000, 'validation':5000, 'test':10000}
SEED = 2026121101

def read(p): return json.loads(Path(p).read_text())
def write(p, value):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_name(p.name+'.tmp'); q.write_text(json.dumps(value,indent=2,default=lambda x:x.item())+'\n'); q.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def progress(stage, **kw):
    z={'stage':stage,'unix_time':time.time(),**kw}; print(json.dumps(z),flush=True)
    write(W/'status'/f'{stage}.json',z)
def raw(seed): return PRE/f'data/nested_raw/seed_{seed}/sctab_seed{seed}_n12800000_raw.h5ad'
def digest(x): return hashlib.sha256(np.asarray(x,dtype='<i8').tobytes()).hexdigest()

def clean(x):
    return 'not reported' if pd.isna(x) or str(x).strip().lower() in {'','unknown','na','nan','none','not reported'} else str(x).strip()
def decode(x): return np.array([v.decode() if isinstance(v,bytes) else str(v) for v in x])
def canonical(ix,v):
    assert np.isfinite(v).all() and (v>=0).all() and np.equal(v,np.floor(v)).all()
    if len(ix)>1 and np.any(ix[1:]<ix[:-1]):
        order=np.argsort(ix,kind='stable'); ix=ix[order]; v=v[order]
    if len(ix)>1 and np.any(ix[1:]==ix[:-1]):
        starts=np.r_[0,np.flatnonzero(ix[1:]!=ix[:-1])+1]; v=np.add.reduceat(v,starts); ix=ix[starts]
    nz=v!=0
    return hashlib.sha256(ix[nz].astype('<i4').tobytes()+v[nz].astype('<i8').tobytes()).hexdigest()

def inventory():
    rows=[]; umi=[]
    for enc,levels in read(ROOT/'generation.json')['meta'].items():
        for n,seed in levels:
            mid=f'sctab_seed{seed}_n{n}_{enc}'
            folder=PRE/f'outputs/cell_extension_12800k/{enc}_checkpoints'/mid
            p=folder/('model/model.pt' if enc=='scvi' else 'model.pt')
            assert (folder/'_SUCCESS').is_file() and p.stat().st_size, str(folder)
            h=sha(p)
            if enc!='scvi': assert (folder/'_SUCCESS').read_text().strip()==h,p
            rows.append(dict(encoder=enc,n_cells=n,seed=seed,resolved_path=str(p),status='VERIFIED',
                             current_sha256=h,origin='pretraining'))
        for seed in range(3):
            for rho in (250,500,1000,2000,4000,7000):
                mid=f'sctab_seed{seed}_n222000_rho{rho:04d}_{enc}'
                folder=Path(f'{enc}_checkpoints')/mid
                rel=folder/('model/model.pt' if enc=='scvi' else 'model.pt')
                p=PRE/'outputs/pretraining_umi_scaling'/rel
                assert (PRE/'outputs/pretraining_umi_scaling'/folder/'_SUCCESS').is_file() and p.stat().st_size, str(folder)
                h=sha(p)
                if enc!='scvi':assert (p.parent/'_SUCCESS').read_text().strip()==h,p
                umi.append(dict(relative_path=str(rel),resolved_path=str(p),sha256=h,
                                model_id=mid,n_cells=222000,sampling_seed=seed,pretraining_seed=seed,
                                retention_rate=rho/10000))
    assert len(rows)==126 and len(umi)==54
    assert len({r['resolved_path'] for r in rows+umi})==180
    write(W/'ENCODER_INVENTORY.json',{'cell_checkpoints':rows,'umi_checkpoints':umi,'verified':sum(r['status']=='VERIFIED' for r in rows),'waiting':sum(r['status']!='VERIFIED' for r in rows),'timestamp':time.time()})
    progress('inventory',status='COMPLETE',verified=sum(r['status']=='VERIFIED' for r in rows),waiting=sum(r['status']!='VERIFIED' for r in rows),umi=len(umi))

def select():
    D.mkdir(parents=True,exist_ok=True)
    if (D/'SELECTION.json').exists():
        z=read(D/'SELECTION.json'); assert sha(D/'candidates.parquet')==z['candidates_sha256']; return
    recipe=read(ROOT/'sampling.json')
    excluded=[]; genes=None; sources=[]
    for seed in range(3):
        p=raw(seed)
        with h5py.File(p,'r') as f:
            ids=f['obs/soma_joinid'][:]; assert len(ids)==12800000 and digest(ids)==recipe['seeds'][seed]
            g=decode(f['var/feature_id'][:]); assert len(g)==19331 and hashlib.sha256('\n'.join(g).encode()).hexdigest()==recipe['genes']
            if genes is None: genes=g
            else: assert np.array_equal(genes,g)
            excluded.append(ids)
        sources.append({'path':str(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns})
    excluded=np.unique(np.concatenate(excluded)); np.save(D/'excluded_ids.npy',excluded)
    write(D/'genes.json',genes.tolist()); progress('select',pretraining_union=len(excluded))
    source=PRE/'manifests/all_sctab/eligible_sctab_obs.parquet'
    obs=pd.read_parquet(source)
    assert digest(obs.soma_joinid)==recipe['universe']
    obs=obs[~obs.soma_joinid.isin(excluded)].copy()
    assert digest(obs.soma_joinid)==recipe['pool']
    catalogue=J/'c2s_description_pipeline/census_datasets_2023-05-15.parquet'
    mapping=pd.read_parquet(catalogue).set_index('dataset_id').collection_id.to_dict()
    obs['collection_id']=obs.dataset_id.astype(str).map(mapping); assert obs.collection_id.notna().all()
    obs['group']=obs.collection_id.astype(str)+'::'+obs.donor_id.astype(str).map(clean)
    groups=sorted(obs.group.unique())
    assert len(groups)==len(recipe['groups'])
    groupmap={g:list(SPLITS)[int(k)] for g,k in zip(groups,recipe['groups']) if k!='-'}
    obs['split']=obs.group.map(groupmap)
    pilot_ids=set(obs.iloc[recipe['exclude']].soma_joinid)
    old_test=set(obs.iloc[recipe['priority']].soma_joinid)
    obs=obs[obs.split.notna() & ~obs.soma_joinid.isin(pilot_ids)]
    selected=[]; counts={}
    for j,(split,n) in enumerate(SPLITS.items()):
        pool=obs[obs.split==split].copy(); counts[split]=len(pool)
        assert len(pool)>=n*3,('insufficient ID-clean candidate pool',split,len(pool))
        pool=pool.iloc[np.random.default_rng(SEED+j).permutation(len(pool))]
        if split=='test':
            pool=pd.concat([pool[pool.soma_joinid.isin(old_test)],pool[~pool.soma_joinid.isin(old_test)]])
        pool=pool.iloc[:n*3].copy(); pool['candidate_rank']=np.arange(len(pool)); selected.append(pool)
    candidates=pd.concat(selected,ignore_index=True); assert candidates.soma_joinid.is_unique
    candidates.to_parquet(D/'candidates.parquet',index=False)
    assert digest(candidates.soma_joinid)==recipe['candidates']
    write(D/'SELECTION.json',dict(status='PASS',seed=SEED,target_splits=SPLITS,
          recipe_sha256=sha(ROOT/'sampling.json'),pretraining_sources=sources,
          candidates_sha256=sha(D/'candidates.parquet')))
    progress('select',status='COMPLETE',candidate_cells=len(candidates),id_clean_pool=counts)

def download():
    import anndata as ad
    import cellxgene_census
    z=read(D/'SELECTION.json'); assert sha(D/'candidates.parquet')==z['candidates_sha256']
    candidates=pd.read_parquet(D/'candidates.parquet'); genes=read(D/'genes.json')
    downloads=D/'downloads'; downloads.mkdir(exist_ok=True)
    all_rows=[]
    with cellxgene_census.open_soma(census_version='2023-05-15') as census:
        for start in range(0,len(candidates),2048):
            block=candidates.iloc[start:start+2048]; path=downloads/f'block_{start:06d}.h5ad'
            if not path.exists():
                obj=cellxgene_census.get_anndata(census=census,organism='Homo sapiens',X_name='raw',obs_coords=block.soma_joinid.astype(int).tolist(),var_value_filter=f'feature_id in {genes!r}',column_names={'obs':['soma_joinid'],'var':['feature_id','feature_name','feature_length']})
                obj.var_names=obj.var.feature_id.astype(str); obj=obj[:,genes].copy()
                obj.obs_names=obj.obs.soma_joinid.astype(str); obj=obj[block.soma_joinid.astype(str).tolist()].copy()
                obj.obs.index.name = "cell_id"
                obj.var.index.name = "gene_id"
                tmp=path.with_suffix('.tmp.h5ad'); obj.write_h5ad(tmp,compression='gzip'); tmp.replace(path)
            obj=ad.read_h5ad(path)
            assert obj.var.feature_id.astype(str).tolist()==genes
            assert np.array_equal(obj.obs.soma_joinid.to_numpy(),block.soma_joinid.to_numpy())
            x=sparse.csr_matrix(obj.X); x.sum_duplicates(); x.eliminate_zeros(); x.sort_indices()
            for i,row in enumerate(block.to_dict('records')):
                lo,hi=x.indptr[i:i+2]
                row.update(profile_sha256=canonical(x.indices[lo:hi],x.data[lo:hi]),block_start=start,block_row=i)
                all_rows.append(row)
            progress('download',cells=len(all_rows),total=len(candidates))
    pd.DataFrame(all_rows).to_parquet(D/'candidate_profiles.parquet',index=False)
    write(D/'DOWNLOAD_COMPLETE.json',{'status':'PASS','cells':len(all_rows),'profiles_sha256':sha(D/'candidate_profiles.parquet'),'selection_sha256':sha(D/'SELECTION.json')})

def audit(seed):
    z=read(D/'DOWNLOAD_COMPLETE.json'); assert sha(D/'candidate_profiles.parquet')==z['profiles_sha256']
    target=set(pd.read_parquet(D/'candidate_profiles.parquet',columns=['profile_sha256']).profile_sha256)
    out=W/'audits'/f'profiles_seed{seed}.json'; p=raw(seed); state={'path':str(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
    previous=read(out) if out.exists() else None
    if previous:
        assert previous['source']==state and previous['candidate_profiles_sha256']==z['profiles_sha256']
    matches=set(previous['overlapping_profiles']) if previous else set(); start=previous['rows_scanned'] if previous else 0
    with h5py.File(p,'r') as f:
        assert decode(f['var/feature_id'][:]).tolist()==read(D/'genes.json')
        x=f['X']; assert x.attrs['encoding-type']=='csr_matrix'; n=len(x['indptr'])-1; assert n==12800000
        for a in range(start,n,10000):
            b=min(n,a+10000); ptr=x['indptr'][a:b+1]; lo=int(ptr[0]); hi=int(ptr[-1]); ix=x['indices'][lo:hi]; v=x['data'][lo:hi]; ptr=ptr-lo
            for j in range(b-a):
                l,h=ptr[j:j+2]; digest=canonical(ix[l:h],v[l:h])
                if digest in target: matches.add(digest)
            if b%100000==0 or b==n:
                write(out,{'status':'PASS' if b==n else 'SCANNING','source':state,'candidate_profiles_sha256':z['profiles_sha256'],'rows_scanned':b,'overlapping_profiles':sorted(matches),'seed':seed})
                progress(f'profile_audit_{seed}',rows_scanned=b,total=n,matches=len(matches))

def finalize():
    import anndata as ad
    audits=[read(W/'audits'/f'profiles_seed{s}.json') for s in range(3)]
    assert all(z['status']=='PASS' and z['rows_scanned']==12800000 for z in audits)
    receipt=read(D/'DOWNLOAD_COMPLETE.json'); assert sha(D/'candidate_profiles.parquet')==receipt['profiles_sha256']
    assert receipt['selection_sha256']==sha(D/'SELECTION.json')
    for seed,z in enumerate(audits):
        p=raw(seed)
        assert z['seed']==seed and z['source']==dict(path=str(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns)
    assert all(z['candidate_profiles_sha256']==receipt['profiles_sha256'] for z in audits)
    bad=set().union(*(set(z['overlapping_profiles']) for z in audits))
    candidates=pd.read_parquet(D/'candidate_profiles.parquet'); excluded=np.load(D/'excluded_ids.npy')
    assert not candidates.soma_joinid.isin(excluded).any()
    panel=pd.read_csv(A/'panel.tsv',sep='\t').feature_id.astype(str).tolist()
    vocab=pickle.load(open(A/'tokens.pkl','rb')); medians=pickle.load(open(A/'medians.pkl','rb'))
    genes=read(D/'genes.json'); supported=[g for g in panel if g in vocab and g in medians and medians[g]>0]
    assert len(supported)==1991
    panel_ix=np.array([genes.index(g) for g in supported]); med=np.array([medians[g] for g in supported],np.float32); token_ids=np.array([vocab[g] for g in supported],np.int64)
    seen=set(bad); rows=[]; matrices=[]; accepted={s:0 for s in SPLITS}; rejected=[]; var=None
    for start,block in candidates.groupby('block_start',sort=True):
        obj=ad.read_h5ad(D/'downloads'/f'block_{start:06d}.h5ad'); x=sparse.csr_matrix(obj.X); x.sum_duplicates(); x.eliminate_zeros(); x.sort_indices(); var=obj.var.copy()
        for row in block.to_dict('records'):
            split=row['split']
            if accepted[split]>=SPLITS[split]: continue
            i=int(row['block_row']); h=row['profile_sha256']; reason=None
            if h in seen: reason='pretraining_or_duplicate_profile'
            elif int(obj.obs.soma_joinid.iloc[i])!=int(row['soma_joinid']) or canonical(x[i].indices,x[i].data)!=h:
                raise ValueError('Candidate block changed after profile audit')
            elif x[i,panel_ix].nnz==0: reason='empty_geneformer_supported_panel'
            if reason: rejected.append({'soma_joinid':int(row['soma_joinid']),'split':split,'reason':reason}); continue
            seen.add(h); accepted[split]+=1; rows.append(row); matrices.append(x[i])
    if accepted!=SPLITS:
        write(W/'COHORT_SHORTFALL.json',{'target':SPLITS,'available':accepted,'policy':'Do not silently reduce target or relax exclusion'}); raise RuntimeError(('Cohort shortfall',accepted))
    cells=pd.DataFrame(rows); assert cells.soma_joinid.is_unique and cells.profile_sha256.is_unique
    for s in SPLITS:
        for t in SPLITS:
            if s!=t: assert set(cells[cells.split==s].group).isdisjoint(cells[cells.split==t].group)
    # Prevent a profile from taking both a training and a held-out role.
    assert not cells.profile_sha256.isin(bad).any()
    def description(r):
        m={k:clean(r[k]) for k in ['cell_type','tissue','disease','development_stage','sex','assay']}
        return f"Cell type: {m['cell_type']}. Tissue: {m['tissue']}. Sample disease annotation: {m['disease']}. Donor developmental stage: {m['development_stage']}. Donor sex: {m['sex']}. Sequencing assay: {m['assay']}."
    recipe=read(ROOT/'sampling.json')
    assert digest(cells.soma_joinid)==recipe['cohort']
    for split,n in SPLITS.items():
        ids=cells.loc[cells.split==split,'soma_joinid']
        assert len(ids)==n and digest(ids)==recipe['splits'][split],split
    cells['target']=[description(r) for r in cells.to_dict('records')]
    targets=sorted(cells.target.unique()); lookup={t:i for i,t in enumerate(targets)}; cells['target_id']=cells.target.map(lookup).astype(np.int32)
    out=D/'cohort'; out.mkdir(exist_ok=True)
    # Positions in every downstream feature bank and conversation file.
    write(out/'split_indices.json',{s:np.flatnonzero(cells.split==s).tolist() for s in SPLITS})
    counts=sparse.vstack(matrices,format='csr'); totals=np.asarray(counts.sum(1)).ravel().astype(np.float32); px=sparse.csr_matrix(counts[:,panel_ix],dtype=np.float32); seqs=[]
    for i in range(len(cells)):
        lo,hi=px.indptr[i:i+2]; ix=px.indices[lo:hi]; v=px.data[lo:hi]; score=v*(10000./max(float(totals[i]),1.))/med[ix]; order=np.argsort(-score,kind='stable')[:1200]; seqs.append(token_ids[ix[order]].astype(np.uint16))
    lengths=np.array(list(map(len,seqs)),np.int32); assert (lengths>0).all()
    np.savez(out/'tokens.npz',ids=cells.soma_joinid.to_numpy(),tokens=np.concatenate(seqs),offsets=np.r_[0,np.cumsum(lengths,dtype=np.int64)],lengths=lengths)
    cells.to_parquet(out/'cells.parquet',index=False); write(out/'targets.json',targets)
    obs=cells.copy(); obs.index=pd.Index(cells.soma_joinid.astype(str),name='cell_id')
    ad.AnnData(counts,obs=obs,var=var).write_h5ad(out/'counts.h5ad',compression='gzip'); sparse.save_npz(out/'panel_counts.npz',px); np.save(out/'totals.npy',totals)
    pd.DataFrame(rejected).to_csv(out/'rejected.csv',index=False)
    coverage={s:{k:int(cells.loc[cells.split==s,k].nunique()) for k in ['cell_type','group','collection_id','tissue']} for s in SPLITS}
    write(out/'COMPLETE.json',{'status':'PASS','splits':SPLITS,'coverage':coverage,'pretraining_cell_id_overlap':0,'pretraining_exact_profile_overlap':0,'downstream_group_overlap':0,'files':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'pretraining_audits':[sha(W/'audits'/f'profiles_seed{s}.json') for s in range(3)],'interpretation':'Unseen cells; not an unseen-pretraining-study benchmark','requires_fresh_alignment_and_chat_training':True})
    progress('cohort',status='COMPLETE',splits=SPLITS,coverage=coverage)

def selftest():
    assert canonical(np.array([2,1,1,3]),np.array([4.,2.,3.,0.]))==canonical(np.array([1,2]),np.array([5.,4.]))
    assert canonical(np.array([1]),np.array([1.]))!=canonical(np.array([1]),np.array([2.]))
    try: canonical(np.array([1]),np.array([np.nan]))
    except AssertionError: pass
    else: raise AssertionError('nonfinite fingerprint accepted')
    write(W/'PREPARATION_SELFTEST.json',{'status':'PASS','canonical_profile_order_duplicate_zero_invariance':True,'nonfinite_rejection':True})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['inventory','select','download','audit','finalize','selftest']); p.add_argument('--seed',type=int); args=p.parse_args()
    (W/'locks').mkdir(parents=True,exist_ok=True)
    lock=(W/'locks'/f'{args.stage}_{args.seed}.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sha(B/'PLAN.json')==(B/'PLAN.sha256').read_text().strip()
    try:
        if args.stage=='audit': assert args.seed in range(3); audit(args.seed)
        else: globals()[args.stage]()
    except Exception as e:
        write(W/'status'/f'FAILED_{args.stage}_{args.seed}.json',{'stage':args.stage,'seed':args.seed,'error':repr(e),'time':time.time()}); raise
