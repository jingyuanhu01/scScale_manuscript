"""Fetch pinned public/gated assets, verify local files and bind run identities."""
import sys
from pathlib import Path
from prepare import ROOT, PRE, B, W, A, read, write, sha

def fetch(name,revision,dest):
    from huggingface_hub import snapshot_download
    snapshot_download(name,revision=revision,local_dir=dest,
                      ignore_patterns=['*.gguf','*.onnx','*.msgpack','*.h5','original/*'])
    return {str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*'))
            if p.is_file() and '.cache' not in p.parts and p.name!='COMPLETE.json'}

def dictionaries():
    folder=ROOT/'foundation_panelB_gpu_transfer_bundle/Application/Layer 1A/models/geneformer_v1_10m/geneformer/gene_dictionaries_30m'
    folder.mkdir(parents=True,exist_ok=True)
    A.mkdir(parents=True,exist_ok=True)
    files={}
    for name,source,digest in [
        ('tokens.pkl','token_dictionary_gc30M.pkl','ab9dc40973fa5224d77b793e2fd114cacf3d08423ed9c4c49caf0ba9c7f218f1'),
        ('medians.pkl','gene_median_dictionary_gc30M.pkl','b3b589bb5ec75040d05fc44dd6bf0184cf87f3c362cf158d196a6ed3b7fe5f39')]:
        p=folder/source
        if not p.exists():
            from huggingface_hub import hf_hub_download
            p.write_bytes(Path(hf_hub_download('ctheodoris/Geneformer','geneformer/gene_dictionaries_30m/'+source)).read_bytes())
        assert sha(p)==digest,source
        (A/name).write_bytes(p.read_bytes())
        files[str(A/name)]=digest
    panel=PRE/'manifests/pca/sctab_hvg_2000.tsv'
    import pandas as pd, hashlib
    assert hashlib.sha256('\n'.join(pd.read_csv(panel,sep='\t').feature_id).encode()).hexdigest()==read(ROOT/'sampling.json')['panel']
    (A/'panel.tsv').write_bytes(panel.read_bytes())
    files[str(A/'panel.tsv')]=sha(panel)
    return files

def encoders():
    files=dictionaries()
    meta=dict(status='PASS',files=files)
    for key,name,revision in [('biobert','dmis-lab/biobert-v1.1','551ca18efd7f052c8dfa0b01c94c2a8e68bc5488'),
                              ('minilm','sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41')]:
        dest=ROOT/'assets'/key
        meta[key]=str(dest)
        meta[key+'_revision']=revision
        for rel,h in fetch(name,revision,dest).items():
            files[str(dest/rel)]=h
    write(A/'manifest.json',meta)

def chat():
    cohort=sha(W/'data/cohort/cells.parquet')
    for family in ('mistral','phi','llama','gpt-oss','qwen'):
        directory=B/'chat'/('configs' if family=='mistral' else 'modern')
        configs=[directory/f'{family}-{e}.json' for e in ('scvi','scgpt')]
        ident=read(configs[0])['identity']
        model,rev=ident['model_id'],ident['revision']
        dest=ROOT/'assets'/family/rev
        files=fetch(model,rev,dest)
        receipt=B.parent/'geneformer_shared_chat/assets/mistral.json' if family=='mistral' else dest/'COMPLETE.json'
        write(receipt,dict(status='PASS',path=str(dest),model_id=model,revision=rev,files=files))
        for path in configs:
            cfg=read(path)
            assert cfg['identity']['revision']==rev and cfg['identity']['model_id']==model
            cfg['identity'].update(weight_inventory_path=str(receipt),weight_inventory_sha256=sha(receipt))
            cfg.update(cohort_sha256=cohort,plan_sha256=sha(B/'PLAN.json'),asset_dir=str(dest))
            write(path,cfg)

def llama():
    for enc in ('scvi','scgpt','geneformer'):
        src=W/f'chat/runs/llama-{enc}'
        dest=src.with_name('llama2-'+enc)
        dest.mkdir(exist_ok=True)
        for name in ('run_identity.json','outputs/features_complete.json','outputs/aligned','data/conversations'):
            path=dest/name
            path.parent.mkdir(exist_ok=True,parents=True)
            assert (src/name).exists()
            if not path.exists():path.symlink_to((src/name).resolve())
            assert path.samefile(src/name)

if __name__=='__main__':
    {'dictionaries':dictionaries,'encoders':encoders,'chat':chat,'llama':llama}[sys.argv[1]]()
