from pathlib import Path
import sys
import pandas as pd
ROOT=Path('/n/holylabs/rongma_lab/Lab/scaling_law');W=ROOT/'jingyuan/figure3_scgpt_pretrained'
sys.path.insert(0,str(ROOT/'jingyuan/scScale_manuscript/figure_3_S2_S16_S18/scripts'))
import plot_scvi
original_read=plot_scvi.read
plot_scvi.read=lambda stage,name:pd.read_csv(W/'plot_data'/name) if stage=='10' else original_read(stage,name)
plot_scvi.main(W/'final',png=True,model_name='scGPT',stage='10',stem='Figure_scGPT')
