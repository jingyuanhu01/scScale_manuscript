"""Restore original layout into a NEW writable workspace; never modify cached artifacts."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,tarfile
ROOT=Path(__file__).resolve().parents[1]
LAB='/n/holylabs/rongma_lab/Lab/scaling_law/jingyuan/'
SCR='/n/netscratch/rongma_lab/Lab/jingyuan/'
TEXT={'.py','.json','.csv','.tsv','.txt','.md','.sh','.yaml','.yml','.R','.tex'}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive-root',dest='cache',type=Path,required=True,help='Locally available preserved archives; no network or authentication');p.add_argument('--work',type=Path,required=True);p.add_argument('--mode',choices=['reference','fresh'],default='reference');a=p.parse_args();a.work=a.work.resolve()
 if a.work.exists():p.error('Use a new work directory; existing runs are never overwritten')
 archives=json.loads((ROOT/'manifests/archives.json').read_text());loaded=[]
 for name,cfg in archives.items():
  base=a.cache/name;manifest=base/'MANIFEST.json';assert manifest.is_file(),'Supply locally available preserved archives with --archive-root';assert hashlib.sha256(manifest.read_bytes()).hexdigest()==cfg['manifest_sha256'];
  payload=json.loads(manifest.read_text())
  for record in payload['files']:
   relative=Path(record['destination'])
   assert not relative.is_absolute() and '..' not in relative.parts
   source=base/relative
   assert source.is_file() and source.stat().st_size==record['bytes'],str(source)
   digest=hashlib.sha256()
   with source.open('rb') as stream:
    for block in iter(lambda:stream.read(8*1024**2),b''):digest.update(block)
   assert digest.hexdigest()==record['sha256'],str(source)
  loaded.append((base,payload))
 a.work.mkdir(parents=True)
 def target(old):
  q=Path(old);assert str(q).startswith('/n/') and '..' not in q.parts,old
  return a.work/str(q).lstrip('/')
 def rewrite(s):return s.replace('/n/',str(a.work)+'/n/')
 def skip(old):
  if any(v in old for v in ['identity_holdout_no_warmup_20261122','ims_component_ablation_20261123']):return True
  if a.mode=='fresh' and any(old.startswith(r) for r in [SCR+'identity_holdout_restart_20261122/runs/',LAB+'identity_holdout_restart_20261122/permanent/']):return True
  return False
 def put(src,dst):
  dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.is_symlink():dst.unlink()
  if src.suffix in TEXT:dst.write_text(rewrite(src.read_text()))
  elif not dst.exists():dst.symlink_to(src.resolve())
 for base,m in loaded:
  mapping=dict(m['source_aliases']);mapping.update({r['source']:r['destination'] for r in m['files']})
  for old,rel in mapping.items():
   if not skip(old):put(base/rel,target(old))
 # Calibration provenance contains the complete pre-fit source tables and historical drivers.
 fit=target(LAB+'virtual_cell_fresh_start_20261112');archive=fit/'fitting_provenance.tar.gz'
 with tarfile.open(archive) as tar:
  for member in tar.getmembers():
   q=Path(member.name)
   if not member.isfile() or q.is_absolute() or '..' in q.parts or '__pycache__' in q.parts:continue
   out=fit/q
   if out.exists():continue
   out.parent.mkdir(parents=True,exist_ok=True);raw=tar.extractfile(member).read()
   out.write_text(rewrite(raw.decode())) if out.suffix in TEXT else out.write_bytes(raw)
 for name in ['comparison_coverage8000_20261117','comparison_beta8000_20261117']:
  source=fit/'frozen_model/fitting_data'/name;dest=fit/name
  for src in source.rglob('*'):
   if src.is_file():put(src,dest/src.relative_to(source))
 # Use the published scientific code, not an opaque downloaded code copy.
 specials={'fit_coverage.py':fit/'comparison_coverage8000_20261117/fit.py','fit_similarity.py':fit/'comparison_beta8000_20261117/fit.py'}
 for r in json.loads((ROOT/'provenance/source_map.json').read_text()):
  if r['kind']=='code':
   src=ROOT/r['path'];dest=specials.get(src.name,target(r['source']));put(src,dest)
 # Explicit source modules for running the plateau-epoch replay.
 put(ROOT/'02_pilot_burnin/code/replay_burnin.py',target(LAB+'pilot_half_prnet_state_20261117/replay_burnin.py'))
 (a.work/'WORKSPACE.json').write_text(json.dumps({'mode':a.mode,'cache':str(a.cache.resolve()),'lab_root':str(target(LAB)),'scratch_root':str(target(SCR)),'source_code':str(ROOT),'shared_prefix_cells':4000,'policy_selected_cells':496000},indent=2));print(a.work)
if __name__=='__main__':main()
