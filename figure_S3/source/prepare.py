from common import *
import csv, gzip, h5py
from scipy.io import mmread
import time
D=LAB/'jingyuan/dogma_seq'
S=LAB/'jingyuan/pretraining_cell_scaling/manifests/pca/sctab_hvg_2000.tsv'
B=LAB/'data/tier1_pbmc_citeseq_10x/10x_128k_flex_totalseqc_universal_v1'
H=D/'representation_benchmark_v2/outputs/01_raw_count_matrices/01_umi_rho100_rep01.h5ad'
split=D/'pca_scaling_pipeline/outputs/06_heldout_cell_scaling'
def strings(x):return np.asarray(x).astype(str)
def gcategories(g):return strings(g['categories'][:])[g['codes'][:]]
def read_h5ad():
 with h5py.File(H,'r') as f:
  ids=strings(f['obs/cell'][:]);genes=strings(f['var/ensembl_id'][:])
  a=f['X'];x=sp.csr_matrix((a['data'][:],a['indices'][:],a['indptr'][:]),shape=tuple(a.attrs['shape']))
  return x,ids,genes
def map_panel(x,geneids,panel):
 lookup={g:i for i,g in enumerate(panel)};a=[];b=[]
 for j,g in enumerate(geneids):
  if g in lookup:a.append(j);b.append(lookup[g])
 m=sp.csr_matrix((np.ones(len(a),dtype=np.int32),(a,b)),shape=(x.shape[1],len(panel)))
 assert len(set(b))==len(panel)
 z=(x@m).tocsr();z.sum_duplicates();assert np.all(z.data==np.rint(z.data))
 return z.astype(np.int32)
def dogma_adt(ids):
 adts=[]; names=None
 for sample,stem in [('DIG_CTRL','GSM5065532_DIG_ctrl_ADT_allCounts'),('DIG_STIM','GSM5065535_DIG_stim_ADT_allCounts')]:
  p=D/'data/processed'/stem
  with gzip.open(str(p)+'.barcodes.txt.gz','rt') as f:bc=[s.strip().removesuffix('-1') for s in f]
  with gzip.open(str(p)+'.proteins.txt.gz','rt') as f:pn=[s.strip() for s in f]
  if names is None:names=pn
  else:assert pn==names
  with gzip.open(str(p)+'.mtx.gz','rb') as f:a=mmread(f).tocsr()
  if a.shape[0]==len(bc):a=a.T.tocsr()
  assert a.shape==(len(pn),len(bc))
  loc={x:i for i,x in enumerate(bc)}
  idx=np.flatnonzero(np.char.startswith(ids,sample+'_'))
  pos=[loc[ids[i][len(sample)+1:].removesuffix('-1')] for i in idx]
  adts.append((idx,a[:,pos].T.toarray()))
 out=np.empty((len(ids),len(names)),dtype=np.float64);seen=np.zeros(len(ids),bool)
 for idx,x in adts:out[idx]=x;seen[idx]=True
 assert seen.all()
 return out
def save(name,x,tot,adt,ids,groups,tr,te,panel,ns,sources):
 assert len(set(ids))==len(ids) and len(te)==5000 and not np.intersect1d(tr,te).size
 assert len(tr)+len(te)==len(ids) and x.shape==(len(ids),len(panel))
 assert np.all(tot>=np.asarray(x.sum(1)).ravel())
 a=np.log1p(adt* (10000/np.maximum(adt.sum(1),1))[:,None])
 # frozen target loading learned only from training pool; no RNA used.
 _,m,l,_=next(pca_prefixes(a[tr],[len(tr)],12))
 y=(a[te]-m)@l
 assert y.shape==(5000,12);basis(y)
 path=ROOT/'data'/name;path.mkdir(exist_ok=True)
 sp.save_npz(path/'panel_counts.npz',x,compressed=False)
 np.savez(path/'fixed.npz',total=tot,ids=ids,groups=groups,train=tr,test=te,target=y,genes=panel,ns=ns)
 write_json(path/'COMPLETE.json',{'dataset':name,'cells':len(ids),'train':len(tr),'test':len(te),'n_grid':ns,'features':len(panel),'full_median_UMI':float(np.median(tot)),'groups':{str(g):int((groups==g).sum()) for g in np.unique(groups)},'zero_RNA':int((tot==0).sum()),'zero_ADT':int((adt.sum(1)==0).sum()),'input_sources':sources,'hashes':{x.name:sha(x) for x in [path/'panel_counts.npz',path/'fixed.npz']}})
 print('DATA_READY',name,len(ids),len(tr),ns,flush=True)
def main():
 x,ids,genes=read_h5ad();paths=sorted(B.glob('*.h5'));assert len(paths)==16
 panel0=[r['feature_id'] for r in csv.DictReader(S.open(),delimiter='\t')]
 common=set(genes);meta=[]
 for p in paths:
  with h5py.File(p) as f:
   g=f['matrix'];gi=strings(g['features/id'][:]);ty=strings(g['features/feature_type'][:]);common&=set(gi[ty=='Gene Expression']);meta.append((gi,ty))
 panel=np.array([g for g in panel0 if g in common]);assert len(panel)==1902
 trids=(split/'06_training_pool_cells.txt').read_text().splitlines();teids=(split/'06_evaluation_cells.txt').read_text().splitlines()
 lookup={s:i for i,s in enumerate(ids)};idx=np.array([lookup[s] for s in trids+teids]);ids=ids[idx];x=x[idx];tot=np.asarray(x.sum(1)).ravel().astype(np.int64)
 groups=np.array(['CTRL' if v.startswith('DIG_CTRL_') else 'STIM' if v.startswith('DIG_STIM_') else 'INVALID' for v in ids]);assert 'INVALID' not in groups
 adt=dogma_adt(ids);z=map_panel(x,genes,panel);del x
 save('DOGMA',z,tot,adt,ids,groups,np.arange(len(trids)),np.arange(len(trids),len(ids)),panel,P['DOGMA_n'],[str(H),str(split),str(S)])
 del z,adt
 parts=[];totals=[];adts=[];labels=[];groups=[]
 for j,(p,(gi,ty)) in enumerate(zip(paths,meta)):
  with h5py.File(p) as f:
   g=f['matrix'];nfeat,nc=map(int,g['shape'][:]);a=sp.csr_matrix((g['data'][:],g['indices'][:],g['indptr'][:]),shape=(nc,nfeat))
   assert np.all(np.isin(ty,['Gene Expression','Antibody Capture']))
   ai=np.flatnonzero(ty=='Antibody Capture');b=a[:,ai].toarray();t=np.asarray(a.sum(1)).ravel().astype(np.int64)-b.sum(1,dtype=np.int64)
   z=map_panel(a,gi,panel);keep=(t>0)&(b.sum(1)>0);bc=strings(g['barcodes'][:])
   parts.append(z[keep]);totals.append(t[keep]);adts.append(b[keep]);labels.append(np.array([f'{j:02d}:{s}' for s in bc[keep]]));groups.append(np.full(keep.sum(),j))
   print('PBMC reaction',j,'eligible',int(keep.sum()),flush=True)
   del a,z,b
 x=sp.vstack(parts,format='csr');tot=np.concatenate(totals);adt=np.concatenate(adts);ids=np.concatenate(labels);groups=np.concatenate(groups)
 te=split_quota(groups,5000,rng(400));tr=np.setdiff1d(np.arange(len(ids)),te);ns=[n for n in P['PBMC140k_n'] if n<=len(tr)]
 if len(tr)<128000 and len(tr)>ns[-1]:ns.append(len(tr))
 save('PBMC140k',x,tot,adt,ids,groups,tr,te,panel,ns,[str(p) for p in paths]+[str(S)])
 write_json(ROOT/'data/COMPLETE.json',{'protocol_sha256':sha(CODE/'protocol.json'),'datasets':P['datasets'],'status':'PASS'})
if __name__=='__main__':main()
