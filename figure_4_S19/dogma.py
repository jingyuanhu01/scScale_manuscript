"""Use the repository's Figure 2 DOGMA inputs and canonical cell order."""
import hashlib, runpy, subprocess, sys
from pathlib import Path
import anndata as ad

run=Path(sys.argv[1]).resolve()
fig2=Path(__file__).resolve().parents[1]/'figure_2_S4_S15'
source=fig2/'upstream_sources/jingyuan/dogma_seq/representation_methods/scripts/01_generate_raw_count_matrices.py'
order=fig2/'02_downsample_replicates/dogma_ordered_cells.txt'
assert hashlib.sha256(order.read_bytes()).hexdigest()=='72eb33098dcd7762a115eec60a2ad4133010fa3e222e18eef8b40885ada71d53'
# The Figure 2 loader expects PROJECT/jingyuan/dogma_seq.
workspace=run/'work'
link=workspace/'jingyuan/dogma_seq'
link.parent.mkdir(exist_ok=True)
if not link.exists():link.symlink_to(workspace/'dogma_seq',target_is_directory=True)
assert link.samefile(workspace/'dogma_seq')
out=workspace/'dogma_seq/pca_scaling_pipeline/outputs'
common=out/'03_umi_scaling/03_common_cells.txt'
common.parent.mkdir(parents=True,exist_ok=True)
common.write_bytes(order.read_bytes())
raw=out/'01_umi_matrices/01_umi_rho100_rep01.h5ad'
raw.parent.mkdir(parents=True,exist_ok=True)
counts,cells,genes,obs,var,_=runpy.run_path(str(source))['load_canonical_inputs'](workspace)
assert set(order.read_text().splitlines()).issubset(cells)
ad.AnnData(counts,obs=obs,var=var).write_h5ad(raw,compression='lzf')
subprocess.run(['Rscript',run/'dogma.R'],check=True)
