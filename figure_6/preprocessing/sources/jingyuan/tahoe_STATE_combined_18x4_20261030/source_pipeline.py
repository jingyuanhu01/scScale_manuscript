#!/usr/bin/env python3
"""Approved 13-condition covariance grid; pilot only, fixed controls, no MI fitting."""
import argparse, hashlib, json, os, pathlib, sys, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from scipy import sparse
BASE=pathlib.Path('/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/tahoe_pilot_20261022')
W=BASE/'pilot_covariance_1977';D=pathlib.Path('/n/holylabs/rongma_lab/Lab/scaling_law/data/Tahoe-100M')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,p)
def rngseed(*a):return int.from_bytes(hashlib.sha256('|'.join(map(str,a)).encode()).digest()[:4],'little')
def uid(plate,sample,barcode,line):return '|'.join(map(str,[plate,sample,barcode,line]))
def cfg():return json.loads((W/'config.json').read_text())
def prepare():
 if (W/'PREPARED.json').exists():print('Already prepared');return
 genes=pd.read_csv(BASE/'shared_gene_audit/gene_detection_summary.csv');genes=genes[(genes.minimum_detected_cells_per_group>=4)&~genes.gene_symbol.fillna('').str.match(r'^(MT-|RPL|RPS)')].sort_values('token_id').reset_index(drop=True);assert len(genes)==1977
 genes['panel_index']=np.arange(len(genes));genes.to_csv(W/'genes.csv',index=False)
 p=pd.read_csv(BASE/'panel/pilot_conditions.csv').sort_values(['cell_name','drug_clean']).reset_index(drop=True);assert len(p)==13 and set(p.plate)=={'plate6'}
 p['group_id']=np.arange(13);p['kind']='treated';p['drug']=p.drug_clean
 c=pd.read_csv(BASE/'panel/control_samples.csv');c=c[c.plate.eq('plate6')].copy();names=sorted(c.cell_name.unique());cm={name:13+i for i,name in enumerate(names)};c['group_id']=c.cell_name.map(cm);c['kind']='control';c['drug']='DMSO_TF'
 lookup=pd.concat([p[['sample','plate','cell_name','cell_line','group_id','kind','drug']],c[['sample','plate','cell_name','cell_line','group_id','kind','drug']]],ignore_index=True)
 assert not lookup.duplicated(['plate','sample','cell_line']).any()
 expected=pd.concat([p[['sample','plate','cell_line','n_cells']],c[['sample','plate','cell_line','n_cells']]],ignore_index=True);expected.to_csv(W/'expected_sample_counts.csv',index=False)
 groups=lookup.drop(columns=['sample']).drop_duplicates().sort_values('group_id').reset_index(drop=True);assert len(groups)==19;groups['control_group_id']=groups.cell_name.map(cm);groups.to_csv(W/'groups.csv',index=False)
 filt=(ds.field('plate')=='plate6')&ds.field('sample').isin(lookup['sample'].unique().tolist())&ds.field('cell_name').isin(names)&(ds.field('pass_filter')=='full')
 cells=ds.dataset(D/'metadata/obs_metadata.parquet',format='parquet').to_table(columns=['plate','sample','cell_name','cell_line','BARCODE_SUB_LIB_ID','tscp_count'],filter=filt).to_pandas()
 cells['cell_name']=cells.cell_name.astype(str);cells['cell_line']=cells.cell_line.astype(str)
 cells=cells.merge(lookup,on=['plate','sample','cell_name','cell_line'],validate='many_to_one')
 check=cells.groupby(['sample','plate','cell_line'],observed=True).size().rename('actual').reset_index().merge(expected,how='outer',validate='one_to_one');assert check.actual.notna().all() and check.n_cells.notna().all() and check.actual.eq(check.n_cells).all()
 cells['cell_uid']=[uid(*x) for x in cells[['plate','sample','BARCODE_SUB_LIB_ID','cell_line']].itertuples(index=False,name=None)];assert cells.cell_uid.is_unique
 cells=cells.sort_values(['group_id','cell_uid']).reset_index(drop=True);cells['group_cell_index']=cells.groupby('group_id').cumcount();cells.to_parquet(W/'cells.parquet',index=False)
 counts=cells.groupby('group_id').size().rename('available_cells').reset_index().merge(groups,on='group_id');counts['cell_grid']=counts.apply(lambda r:','.join(str(n) for n in [64,128,256,512,1024,2048,4096] if n<=r.available_cells) if r.kind=='treated' else 'fixed_all_cells',axis=1);counts.to_csv(W/'available_cells.csv',index=False)
 config={'cell_grid':[64,128,256,512,1024,2048,4096],'retention_grid':[.1,.2,.35,.5,.7,.85,1.],'replicates':3,'p':1977,'extract_chunks':16,'target_depth':10000,'seed':20261022,'scope':'13 pilot combinations on plate6 only; 6 matched controls','control_policy':'All full-QC matched plate6 controls, pooled within cell line; one unthinned covariance, fixed across every treated grid point.','gene_policy':'User-approved exact 1977 list: detected >=4/80 cells in all 108 feasibility groups, excluding MT-/RPL/RPS. This feasibility panel used both plates and off-cross groups; not a strictly prospective feature selection.','normalization':'scScale default counts convention: restrict to fixed panel, library-normalize over that panel to 10000, log1p, center each gene; scale=False; covariance Z.T@Z/n.','U_definition':'U_full_median is achieved median full-transcriptome UMI; U_panel_median also saved. Later effective fit must explicitly choose one consistent U_col; do not equate them.','thinning':'Nested binomial retention on integer panel counts; outside-panel total independently binomial-thinned to record full-transcriptome depth. Same cells across UMI levels, nested cell prefixes across n within each repeat. No zero-cell filtering.','source_count_encoding':'Drop the first CLS marker token 1/expression -2 from every source cell before UMI sums or integer thinning.','source_revision':'349e2a55f5538a3e73b32a06c6bdd8e9e87011e8','genes_sha256':sha(W/'genes.csv'),'cell_manifest_sha256':sha(W/'cells.parquet'),'fit_status':'No MI or scaling-surface fit in this stage.'}
 save(W/'config.json',config);shards=sorted(str(p) for p in (D/'data').glob('train-*.parquet'));assert len(shards)==3388;save(W/'shards.json',shards)
 save(W/'PREPARED.json',{'cells':len(cells),'treated_cells':int((cells.kind=='treated').sum()),'control_cells':int((cells.kind=='control').sum()),'genes':1977,'expected_treated_grid_points':1701,'expected_fixed_controls':6});print((W/'PREPARED.json').read_text(),flush=True)
def extract(i):
 root=W/'extracted';root.mkdir(exist_ok=True);done=root/f'chunk_{i:02d}.json'
 if done.exists():print('Extraction already complete',i);return
 cells=pd.read_parquet(W/'cells.parquet');keys=cells.set_index('cell_uid')[['group_id','group_cell_index','tscp_count']].to_dict('index');genes=pd.read_csv(W/'genes.csv');tokens=genes.token_id.to_numpy(dtype=np.int64);lut=np.full(int(tokens.max())+1,-1,dtype=np.int32);lut[tokens]=np.arange(len(tokens),dtype=np.int32)
 filt=(ds.field('plate')=='plate6')&ds.field('sample').isin(cells['sample'].unique().tolist())&ds.field('cell_line_id').isin(cells.cell_line.unique().tolist())
 matrices=[];metadata=[];shards=json.loads((W/'shards.json').read_text())[i::cfg()['extract_chunks']]
 for j,path in enumerate(shards):
  tab=ds.dataset(path,format='parquet').to_table(columns=['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id','genes','expressions'],filter=filt)
  if tab.num_rows:
   m=tab.select(['plate','sample','BARCODE_SUB_LIB_ID','cell_line_id']).to_pydict();us=[uid(*x) for x in zip(m['plate'],m['sample'],m['BARCODE_SUB_LIB_ID'],m['cell_line_id'])];ix=[k for k,u in enumerate(us) if u in keys]
   if ix:
    tab=tab.take(pa.array(ix,type=pa.int64()));us=[us[k] for k in ix]
    ga=tab['genes'].combine_chunks();va=tab['expressions'].combine_chunks();off=ga.offsets.to_numpy().astype(np.int64);assert np.array_equal(off,va.offsets.to_numpy());gt=ga.values.to_numpy();val=va.values.to_numpy();assert np.isfinite(val).all()
    # Tahoe prepends a CLS marker (gene token 1, expression -2) to each cell.
    assert np.all(gt[off[:-1]]==1) and np.all(val[off[:-1]]==-2)
    biological=np.ones(len(gt),dtype=bool);biological[off[:-1]]=False
    assert (val[biological]>=0).all() and np.allclose(val[biological],np.rint(val[biological]),atol=1e-6)
    row=np.repeat(np.arange(len(us)),np.diff(off));full=np.bincount(row[biological],weights=val[biological],minlength=len(us)).astype(np.int64);assert np.array_equal(full,np.array([keys[u]['tscp_count'] for u in us]))
    mapped=np.full(len(gt),-1,dtype=np.int32);inside=gt<len(lut);mapped[inside]=lut[gt[inside]];keep=biological&(mapped>=0)&(val>0)
    X=sparse.csr_matrix((np.rint(val[keep]).astype(np.int32),(row[keep],mapped[keep])),shape=(len(us),1977));matrices.append(X)
    metadata.append(pd.DataFrame([{'cell_uid':u,'group_id':keys[u]['group_id'],'group_cell_index':keys[u]['group_cell_index'],'full_umi':int(full[k])} for k,u in enumerate(us)]))
  if (j+1)%40==0:print('extract',i,'shards',j+1,'cells',sum(x.shape[0] for x in matrices),flush=True)
 if matrices:
  X=sparse.vstack(matrices,format='csr');sparse.save_npz(root/f'chunk_{i:02d}_counts.npz',X);pd.concat(metadata,ignore_index=True).to_parquet(root/f'chunk_{i:02d}_cells.parquet',index=False);n=X.shape[0]
 else:n=0
 save(done,{'chunk':i,'cells':n,'shards':len(shards)});print('EXTRACT COMPLETE',i,n,flush=True)
def assemble():
 if (W/'ASSEMBLED.json').exists():print('Already assembled');return
 matrices=[];metadata=[]
 for i in range(cfg()['extract_chunks']):
  r=json.loads((W/'extracted'/f'chunk_{i:02d}.json').read_text())
  if r['cells']:matrices.append(sparse.load_npz(W/'extracted'/f'chunk_{i:02d}_counts.npz'));metadata.append(pd.read_parquet(W/'extracted'/f'chunk_{i:02d}_cells.parquet'))
 X=sparse.vstack(matrices,format='csr');m=pd.concat(metadata,ignore_index=True);expected=pd.read_parquet(W/'cells.parquet');assert m.cell_uid.is_unique and set(m.cell_uid)==set(expected.cell_uid)
 (W/'counts').mkdir(exist_ok=True)
 for gid,b in m.groupby('group_id'):
  ix=b.sort_values('group_cell_index').index.to_numpy();x=X[ix];meta=m.loc[ix].reset_index(drop=True);assert np.array_equal(meta.group_cell_index.to_numpy(),np.arange(len(ix)));sparse.save_npz(W/'counts'/f'g{gid:02d}.npz',x);meta.to_parquet(W/'counts'/f'g{gid:02d}_cells.parquet',index=False)
 save(W/'ASSEMBLED.json',{'cells':len(m),'groups':19,'p':X.shape[1],'panel_counts_sha256':sha(W/'genes.csv')});print('ASSEMBLED',X.shape,flush=True)
def calculate(path,B,full,indices,extra):
 n,p=B.shape;total=B.sum(axis=1).astype(float);Z=np.log1p(B/np.maximum(total,1)[:,None]*10000);mu=Z.mean(axis=0);Z-=mu;cov=(Z.T@Z)/n;cov=(cov+cov.T)/2
 M=(Z@Z.T)/n if n<p else cov;ev=np.linalg.eigvalsh(M)[::-1];tol=max(float(ev[0])*1e-10,1e-12);negative=float(ev.min());assert negative>=-tol;ev=ev[ev>tol]
 assert np.isfinite(cov).all() and len(ev)<=min(n-1,p) and np.allclose(ev.sum(),np.trace(cov),rtol=1e-8,atol=1e-8)
 info={'n':int(n),'p':int(p),'U_full_median':float(np.median(full)),'U_full_mean':float(np.mean(full)),'U_panel_median':float(np.median(total)),'U_panel_mean':float(np.mean(total)),'zero_panel_cells':int((total==0).sum()),'positive_rank':len(ev),'covariance_trace':float(np.trace(cov)),'minimum_eigenvalue_before_tolerance':negative,**extra}
 path.parent.mkdir(exist_ok=True,parents=True)
 with open(str(path)+'.tmp','wb') as f:np.savez_compressed(f,covariance=cov.astype(np.float32),eigenvalues=ev,gene_mean=mu,panel_umi=total,full_umi=full,cell_indices=indices,metadata_json=np.array(json.dumps(info)))
 os.replace(str(path)+'.tmp',path);return info

def reference(gid):
 out=W/'controls'/f'g{gid:02d}.npz'
 if out.exists():
  receipt=W/'controls'/f'g{gid:02d}.json'
  if not receipt.exists():
   with np.load(out) as z:info=json.loads(str(z['metadata_json']))
   save(receipt,{**info,'file_sha256':sha(out)})
  print('Reference already complete',gid);return
 X=sparse.load_npz(W/'counts'/f'g{gid:02d}.npz');m=pd.read_parquet(W/'counts'/f'g{gid:02d}_cells.parquet');info=calculate(out,X.toarray().astype(np.int64),m.full_umi.to_numpy(),m.group_cell_index.to_numpy(),{'group_id':gid,'kind':'fixed_control','rho':1.0});save(W/'controls'/f'g{gid:02d}.json',{**info,'file_sha256':sha(out)});print('REFERENCE COMPLETE',gid,flush=True)
def grid(gid):
 config=cfg();out=W/'covariances'/f'g{gid:02d}';done=out/'COMPLETE.json'
 if done.exists():print('Grid already complete',gid);return
 X=sparse.load_npz(W/'counts'/f'g{gid:02d}.npz');m=pd.read_parquet(W/'counts'/f'g{gid:02d}_cells.parquet');ns=[n for n in config['cell_grid'] if n<=X.shape[0]];nmax=max(ns);group=pd.read_csv(W/'groups.csv').set_index('group_id').loc[gid];ctrl=W/'controls'/f'g{int(group.control_group_id):02d}.npz';assert ctrl.exists();control_hash=sha(ctrl);records=[];permutations={}
 for rep in range(3):
  cs=rngseed(20261022,'cells',gid,rep);perm=np.random.default_rng(cs).permutation(X.shape[0])[:nmax];permutations[f'rep_{rep}']=perm.tolist();B=X[perm].toarray().astype(np.int64);outside=m.full_umi.to_numpy()[perm]-B.sum(axis=1);assert (outside>=0).all();last=1.
  for rho in sorted(config['retention_grid'],reverse=True):
   ts=rngseed(20261022,'thin',gid,rep,rho);rng=np.random.default_rng(ts)
   if rho<last:B=rng.binomial(B,rho/last);outside=rng.binomial(outside,rho/last)
   full=B.sum(axis=1)+outside;last=rho
   for n in ns:
    file=out/f'rep{rep}_rho{rho:.2f}_n{n:04d}.npz'
    if file.exists():
     with np.load(file) as z:info=json.loads(str(z['metadata_json']))
    else:info=calculate(file,B[:n],full[:n],perm[:n],{'group_id':gid,'kind':'treated_grid','rho':rho,'replicate':rep,'cell_seed':cs,'thinning_seed':ts,'control_group_id':int(group.control_group_id),'control_sha256':control_hash})
    records.append({'file':file.name,**info})
   print('GRID',gid,'repeat',rep,'rho',rho,'complete',flush=True)
 out.mkdir(exist_ok=True,parents=True);pd.DataFrame(records).to_csv(out/'manifest.csv',index=False);save(out/'cell_draws.json',permutations)
 spectra=[]
 for r in records:
  with np.load(out/r['file']) as z:ev=z['eigenvalues']
  spectra.append(pd.DataFrame({'file':r['file'],'rank':np.arange(1,len(ev)+1),'eigenvalue':ev,'n':r['n'],'p':r['p'],'U_full_median':r['U_full_median'],'U_panel_median':r['U_panel_median']}))
 pd.concat(spectra,ignore_index=True).to_csv(out/'spectra.csv.gz',index=False,compression='gzip')
 save(done,{'group_id':gid,'outputs':len(records),'expected':len(ns)*7*3,'control_sha256':control_hash,'manifest_sha256':sha(out/'manifest.csv')});print('GRID COMPLETE',gid,flush=True)
def verify():
 groups=pd.read_csv(W/'groups.csv');rows=[]
 for gid in range(13):
  out=W/'covariances'/f'g{gid:02d}';r=json.loads((out/'COMPLETE.json').read_text());assert r['outputs']==r['expected'] and r['manifest_sha256']==sha(out/'manifest.csv');a=pd.read_csv(out/'manifest.csv');assert len(a)==r['outputs'];assert all((out/f).exists() for f in a.file);rows.append(a)
 for gid in range(13,19):
  ref=W/'controls'/f'g{gid:02d}.npz';r=json.loads((W/'controls'/f'g{gid:02d}.json').read_text());assert r['file_sha256']==sha(ref)
 a=pd.concat(rows,ignore_index=True);assert len(a)==1701;a=a.merge(groups,on='group_id',validate='many_to_one');a.to_csv(W/'grid_manifest.csv',index=False)
 save(W/'COMPLETE.json',{'treated_covariance_matrices':len(a),'fixed_control_matrices':6,'gene_count':1977,'all_conditions_complete':True,'scope':'13 plate6 pilot conditions only','no_MI_or_surface_fit_performed':True,'pipeline_sha256':sha(W/'pipeline.py'),'gene_panel_sha256':sha(W/'genes.csv')});print((W/'COMPLETE.json').read_text(),flush=True)
p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','extract','assemble','reference','grid','verify']);p.add_argument('--index',type=int,default=0);a=p.parse_args();W.mkdir(exist_ok=True,parents=True)
if a.stage in ['extract','reference','grid']:globals()[a.stage](a.index)
else:globals()[a.stage]()
