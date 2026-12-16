"""Prepare S19 from GEO count matrices and the published DOGMA cell order."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

def prepare_rna(folder,cells,out):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from scipy.io import mmread

    assert len(cells)==len(set(cells))==21524
    blocks=[]
    names=[]
    genes=None
    for accession,sample in [('GSM5065531','DIG_CTRL'),('GSM5065534','DIG_STIM')]:
        prefix=f'{accession}_{sample}_GExp_ATAC_filtered_'
        features=pd.read_csv(folder/(prefix+'features.tsv.gz'),sep='\t',header=None)
        barcodes=pd.read_csv(folder/(prefix+'barcodes.tsv.gz'),header=None)[0]
        match=pd.Index(sample+'_'+barcodes.str.replace(r'-1$','','regex'))
        subset=[x for x in cells if x.startswith(sample+'_')]
        idx=match.get_indexer([x.removesuffix('-1') for x in subset])
        assert min(idx)>=0
        rna=features[2].eq('Gene Expression')
        ids=features.loc[rna,0].str.split('.',regex=False).str[0].to_numpy()
        if genes is None:genes=ids
        assert len(ids)==36601 and np.array_equal(ids,genes)
        x=mmread(str(folder/(prefix+'matrix.mtx.gz'))).tocsr()
        assert x.shape==(len(features),len(barcodes)) and x.data.min()>=0
        blocks.append(x[rna.to_numpy()][:,idx].T.tocsr().astype(np.int32))
        names.extend(subset)
        del x
    index=pd.Index(names).get_indexer(cells)
    assert min(index)>=0
    counts=sparse.vstack(blocks,format='csr')[index]
    var=pd.DataFrame({'ensembl_id':genes},index=pd.Index(genes,name='gene'))
    raw=out/'01_umi_matrices/01_umi_rho100_rep01.h5ad'
    raw.parent.mkdir(parents=True,exist_ok=True)
    ad.AnnData(counts,obs=pd.DataFrame(index=cells),var=var).write_h5ad(raw,compression='lzf')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()

def download(folder,files):
    folder.mkdir(parents=True,exist_ok=True)
    missing=set()
    for name,expected in files.items():
        path=folder/name
        if not path.exists():
            missing.add(name)
        elif digest(path)!=expected:
            raise ValueError(f'Unexpected GEO file: {path}')
    if not missing:
        return
    url='https://ftp.ncbi.nlm.nih.gov/geo/series/GSE166nnn/GSE166188/suppl/GSE166188_RAW.tar'
    # Stream the archive without extracting arbitrary paths or storing fragment files.
    with urllib.request.urlopen(url,timeout=180) as src,tarfile.open(fileobj=src,mode='r|') as archive:
        for member in archive:
            name=Path(member.name).name
            if name not in missing or not member.isfile():
                continue
            path=folder/name
            tmp=path.with_suffix('.part')
            with archive.extractfile(member) as entry,tmp.open('wb') as dest:
                shutil.copyfileobj(entry,dest,2**20)
            if digest(tmp)!=files[name]:
                raise ValueError(f'GEO checksum mismatch: {name}')
            tmp.replace(path)
            missing.remove(name)
            if not missing:
                break
    if missing:
        raise FileNotFoundError(sorted(missing))

def main(run,metadata):
    order=Path(__file__).resolve().parents[1]/'figure_2_S4_S15/02_downsample_replicates/dogma_ordered_cells.txt'
    assert digest(order)=='72eb33098dcd7762a115eec60a2ad4133010fa3e222e18eef8b40885ada71d53'
    import pandas as pd
    labels=pd.read_csv(metadata,index_col=0)
    assert labels.index.is_unique and 'cell_type' in labels
    labels=labels.loc[order.read_text().splitlines(),['cell_type']]
    assert labels.cell_type.notna().all() and labels.cell_type.nunique()==9
    labels.to_csv(run/'dogma/cell_types.csv',index=False)
    base=run/'work/dogma_seq'
    folder=base/'data/processed'
    out=base/'pca_scaling_pipeline/outputs'
    download(folder,json.loads((run/'dogma/files.json').read_text()))
    common=out/'03_umi_scaling/03_common_cells.txt'
    common.parent.mkdir(parents=True,exist_ok=True)
    common.write_bytes(order.read_bytes())
    prepare_rna(folder,order.read_text().splitlines(),out)
    subprocess.run(['Rscript',run/'dogma.R'],check=True)
    for name,expected in [('evaluation','fd585e79a54b9b39cef91211325100f4e373343011fb1338aa3ea2b97b483959'),
                          ('training_pool','783ced1c3a4ba21618efbee3c10f9e818f0f39e15d2a5f0936904970e4f6b3ee')]:
        assert digest(out/f'06_heldout_cell_scaling/06_{name}_cells.txt')==expected,name

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--metadata',type=Path,required=True,help='External DOGMA annotation CSV, indexed by cell and containing cell_type')
    args=parser.parse_args()
    main(args.run.resolve(),args.metadata)
