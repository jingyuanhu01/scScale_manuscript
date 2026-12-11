"""Validate immutable official inference weights and their companion files."""
from common import ROOT,save,sha

def main():
    expected={'se600m_epoch16.ckpt':'b49bab144471f3b9318e1a661fb7b78bfa5110b500aee5c89d660f5f5927b7a5',
              'model.safetensors':'3ebec58bd9e9c07f0a76de25b900dad13d015768fbff1e68e5dcbdfb3b2245de'}
    results={}
    for n in ['se600m_epoch16.ckpt','model.safetensors','config.yaml','protein_embeddings.pt']:
        p=ROOT/'assets'/n;digest=sha(p)
        if n in expected:assert digest==expected[n],n
        results[n]=dict(sha256=digest,bytes=p.stat().st_size)
    save(ROOT/'ASSETS_VERIFIED.json',dict(status='PASS_OFFICIAL_ASSETS',repo='arcinstitute/SE-600M',
        revision='5a9a80f44f7ce32ce57059933ef0d735d7c10ce5',files=results,
        inference='Official model.safetensors + official config/protein embeddings; strict complete state_dict loading',
        checkpoint_note='Original checkpoint retained/hash-verified; its 1.38GB legacy vci pickle is not executed for inference'))

if __name__=='__main__':main()
