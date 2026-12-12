"""Frozen pretrained scGPT companion, in the same layout as scVI."""
from plot_scvi import main as plot_companion

def main(out,png=False):
    plot_companion(out,png,model_name='scGPT',stage='10',stem='FigureS21_scGPT')
