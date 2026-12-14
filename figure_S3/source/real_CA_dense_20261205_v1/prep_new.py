from common_dense import *
import h5py,sys
PANEL=np.load(BASE/'data/PBMC140k/fixed.npz',allow_pickle=False)['genes']
def extract(a,genes,ty,panel):
    gi=np.flatnonzero(ty=='Gene Expression');ai=np.flatnonzero(ty=='Antibody Capture')
    loc={g:i for i,g in enumerate(genes) if ty[i]=='Gene Expression'}
    panelind=np.array([loc[g] for g in panel]);z=a[:,panelind].tocsr()
    b=a[:,ai].toarray()
    assert np.all(a.data>=0) and np.all(a.data==np.rint(a.data))
    tot=np.asarray(a[:,gi].sum(axis=1)).ravel().astype(np.int64)
    keep=(tot>0)&(b.sum(1)>0)
    return z[keep].astype(np.int32),tot[keep],b[keep],keep
def save(name,x,tot,adt,ids,groups,panel,source,n_candidates):
    assert len(ids)>=11000 and len(set(ids))==len(ids) and x.shape==(len(ids),len(panel)) and adt.shape[1]>=12
    te=split_quota(groups,5000,rng(31,0 if name=='COMBAT' else 1))
    avail=np.setdiff1d(np.arange(len(ids)),te)
    if len(avail)>128000:
        tr=avail[split_quota(groups[avail],128000,rng(32,0 if name=='COMBAT' else 1))]
    else:tr=avail
    ids_keep=np.sort(np.r_[tr,te]);lookup=np.full(len(ids),-1,int);lookup[ids_keep]=np.arange(len(ids_keep));tr=lookup[tr];te=lookup[te]
    x=x[ids_keep];tot=tot[ids_keep];adt=adt[ids_keep];ids=ids[ids_keep];groups=groups[ids_keep]
    a=np.log1p(adt.astype(np.float64)*(10000/np.maximum(adt.sum(1),1))[:,None])
    _,m,l,_=next(pca_prefixes(a[tr],[len(tr)],12));y=(a[te]-m)@l;basis(y)
    assert len(tr)>=6000 and len(te)==5000 and not np.intersect1d(tr,te).size
    out=ROOT/'data'/name;out.mkdir(parents=True,exist_ok=True)
    sp.save_npz(out/'panel_counts.npz',x,compressed=False);np.savez(out/'fixed.npz',total=tot,ids=ids,groups=groups,train=tr,test=te,target=y,genes=panel,ns=ngrid(len(tr)))
    write_json(out/'COMPLETE.json',dict(dataset=name,candidate_rows=n_candidates,eligible_rows_before_cap=int(len(lookup)),cells=len(ids),train=len(tr),test=len(te),features=len(panel),adt_features=adt.shape[1],n_grid=ngrid(len(tr)),source=str(source),median_umi=float(np.median(tot)),data_protocol_sha256=sha(CODE/'protocol.json'),hashes={x.name:sha(x) for x in [out/'panel_counts.npz',out/'fixed.npz']}))
    print('PREP READY',name,len(tr),len(te),len(panel),flush=True)
def combat():
    source=LAB/'data/COMBAT_CITESeq/COMBAT-CITESeq-DATA.h5ad'
    with h5py.File(source) as f:
        a=f['layers/raw'];genes=f['var/gene_ids'][:].astype(str);ty=f['var/__categories/feature_types'][:].astype(str)[f['var/feature_types'][:]]
        pool=f['obs/Pool_ID'][:].astype(int);ch=f['obs/Channel_ID'][:].astype(int);groups=(pool*1000+ch).astype(int);ids=f['obs/_index'][:].astype(str)
        select=split_quota(groups,145000,rng(30,0));panel=np.array([g for g in PANEL if g in set(genes[ty=='Gene Expression'])]);assert len(panel)==1902
        ip=a['indptr'][:];parts=[];tts=[];bts=[];kept=[]
        for start in range(0,len(ids),4096):
            stop=min(start+4096,len(ids));j0,j1=np.searchsorted(select,[start,stop]);pick=select[j0:j1]
            if not len(pick):continue
            i0,i1=int(ip[start]),int(ip[stop]);mat=sp.csr_matrix((a['data'][i0:i1],a['indices'][i0:i1],ip[start:stop+1]-i0),shape=(stop-start,len(genes)))
            z,t,b,k=extract(mat[pick-start],genes,ty,panel);parts.append(z);tts.append(t);bts.append(b);kept.append(pick[k])
            if start%65536==0:print('COMBAT streamed',start,'/',len(ids),flush=True)
        idx=np.concatenate(kept);save('COMBAT',sp.vstack(parts,format='csr'),np.concatenate(tts),np.concatenate(bts),ids[idx],groups[idx],panel,source,len(select))
def flex():
    source=next((LAB/'data/tier1_pbmc_citeseq_10x/10x_16k_flexv2_totalseqc_universal_v2').glob('*.h5'))
    with h5py.File(source) as f:
        a=f['matrix'];genes=a['features/id'][:].astype(str);ty=a['features/feature_type'][:].astype(str);ids=a['barcodes'][:].astype(str);nc=len(ids)
        panel=np.array([g for g in PANEL if g in set(genes[ty=='Gene Expression'])]);assert len(panel)==1900
        mat=sp.csr_matrix((a['data'][:],a['indices'][:],a['indptr'][:]),shape=(nc,len(genes)));z,t,b,k=extract(mat,genes,ty,panel)
        save('FlexV2',z,t,b,ids[k],np.zeros(k.sum(),int),panel,source,nc)
if __name__=='__main__':
    if sys.argv[1]=='COMBAT':combat()
    elif sys.argv[1]=='FlexV2':flex()
