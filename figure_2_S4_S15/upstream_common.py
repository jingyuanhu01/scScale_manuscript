"""Shared workspace setup for the original sampling and representation code."""
from pathlib import Path
import os,shutil,subprocess,sys,json
HERE=Path(__file__).resolve().parent
BUNDLE=HERE/'upstream_sources'
BENCH=Path('jingyuan/dogma_seq/representation_methods')
COMBAT=Path('jingyuan/combat_batch_scaling')
PRETRAINED=Path('jingyuan/dogma_seq/pretrained_encoders')
def workspace(path):
    root=Path(path).expanduser().resolve()
    if root==BUNDLE.resolve():raise ValueError('Use a separate working directory, not upstream_sources.')
    root.mkdir(parents=True,exist_ok=True)
    for name in ['jingyuan','singlecell_representation_models']:
        for src in (BUNDLE/name).rglob('*'):
            if not src.is_file() or '__pycache__' in src.parts: continue
            dst=root/src.relative_to(BUNDLE)
            if dst.is_file() and dst.stat().st_size==src.stat().st_size and dst.stat().st_mtime_ns==src.stat().st_mtime_ns: continue
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    return root
def invoke(command,root,dry_run=False,env_updates=None):
    command=[str(x) for x in command]
    print(json.dumps({'workspace':str(root),'command':command,'execute':not dry_run,'environment':env_updates or {}}),flush=True)
    if not dry_run:
        env=os.environ.copy();env['SCSCALE_PROJECT']=str(root);env.update(env_updates or {})
        subprocess.run(command,env=env,check=True)
