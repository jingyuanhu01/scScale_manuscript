# Stage environments

Use separate Linux Python 3.10 environments. These are direct dependency pins and observed versions, not full transitive lockfiles. Choose CUDA wheels compatible with the driver. Do not combine Mistral and modern Transformers in one environment.

| Stage | Core dependencies |
|---|---|
| Counts, panel, cohort, PCA, DOGMA input | numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 anndata==0.11.4 h5py==3.16.0 pyarrow==21.0.0 scanpy==1.11.5 cellxgene-census==1.17.0 obonet==1.3.0 networkx==3.4.2 scikit-learn==1.7.2 umap-learn==0.5.12 matplotlib |
| Encoder assets | Counts environment plus huggingface-hub |
| scGPT and Geneformer pretraining | torch==2.11.0 transformers==5.13.0 anndata==0.11.4 numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 and the scGPT source below |
| scVI pretraining | scvi-tools==1.3.3 torch==2.13.0 anndata==0.11.4 numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 |
| Alignment | Encoder environment plus transformers, pyarrow, h5py and scikit-learn. Use the scGPT source for scGPT. |
| chat-data, Mistral training and generation | torch==2.1.1 numpy==1.26.4 transformers==4.45.2 peft==0.13.2 accelerate==1.0.1 tokenizers==0.20.3 huggingface-hub==0.26.2 anndata==0.10.2 pandas scipy pyarrow h5py sentencepiece |
| modern, geneformer-chat, remaining training and generation | torch==2.11.0 numpy==2.2.6 transformers==5.13.0 peft==0.21.2 accelerate==1.15.0 huggingface-hub==1.22.0 pandas scipy pyarrow h5py sentencepiece |
| score and export | Mistral environment plus scikit-learn, umap-learn and Matplotlib. R 4.4 with Matrix and irlba for evaluation and refits. |

Use the experiment's scGPT checkout and its model dependencies on PYTHONPATH. The driver uses the active Python interpreter. The depth shell workers use the active environment's python command.

```sh
git clone https://github.com/bowang-lab/scGPT.git "$ROOT/scGPT"
git -C "$ROOT/scGPT" checkout cebd6fae655b9c585a4807daa3ac31bb764f06b4
export PYTHONPATH="$ROOT/scGPT${PYTHONPATH:+:$PYTHONPATH}"
```

The original generation worker checks for one device above 78 GB, or two above 135 GB for Llama. The two-device training worker checks for H200s. Training and generation are separate from the CPU plotting path.
