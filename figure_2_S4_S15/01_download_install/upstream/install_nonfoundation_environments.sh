#!/usr/bin/env bash

set -euo pipefail

PROJECT=${SCSCALE_PROJECT:?Set SCSCALE_PROJECT}
BENCHMARK="$PROJECT/jingyuan/dogma_seq/representation_benchmark_v2"
STORE="$PROJECT/singlecell_representation_models"
ENV_ROOT="$STORE/environments"
SOURCE_ROOT="$STORE/sources"
MAMBA=${MAMBA_EXE:-micromamba}
MODERN=${SCSCALE_MODERN_ENV:?Set SCSCALE_MODERN_ENV}

mkdir -p "$ENV_ROOT" "$STORE/manifests"

create_environment() {
    local prefix=$1
    local manifest=$2
    local sentinel=$3
    if [[ ! -x "$prefix/$sentinel" ]]; then
        "$MAMBA" create --yes --prefix "$prefix" --file "$manifest"
    fi
}

case "${SETUP_TASK:?Set SETUP_TASK}" in
    0)
        ln -sfn "$MODERN" "$ENV_ROOT/modern-scvi-py311"
        "$MODERN/bin/python" -m pip install --upgrade-strategy only-if-needed \
            phate pydiffmap
        ;;
    1)
        prefix="$ENV_ROOT/nonfoundation-r44"
        create_environment "$prefix" "$BENCHMARK/envs/nonfoundation-r44.yaml" bin/Rscript
        # Reconcile an existing prefix as well as creating a new one. This is
        # required when the manifest gains compiled CRAN dependencies.
        "$MAMBA" install --yes --prefix "$prefix" --file "$BENCHMARK/envs/nonfoundation-r44.yaml"
        export PATH="$prefix/bin:$PATH"
        "$prefix/bin/Rscript" -e 'if (!requireNamespace("scDHA", quietly=TRUE)) install.packages("scDHA", repos="https://cloud.r-project.org")'
        "$prefix/bin/Rscript" -e 'if (!torch::torch_is_installed()) torch::install_torch()'
        "$prefix/bin/Rscript" -e 'stopifnot(requireNamespace("glmpca", quietly=TRUE), requireNamespace("zinbwave", quietly=TRUE), requireNamespace("NMF", quietly=TRUE), requireNamespace("scDHA", quietly=TRUE))'
        ;;
    2)
        prefix="$ENV_ROOT/concerto-dca-tf24"
        create_environment "$prefix" "$BENCHMARK/envs/concerto-dca-tf24.yaml" bin/python
        "$prefix/bin/python" -m pip install tensorflow==2.4.1 keras==2.4.3 \
            numpy==1.19.5 pandas==1.1.5 scipy==1.5.4 scikit-learn==0.24.2 \
            scanpy==1.7.1 loompy==3.0.6 openTSNE==0.4.4 \
            umap-learn==0.5.1 h5py==2.10.0 Pillow==8.4.0 kopt==0.1.0 PyYAML==5.4.1
        "$prefix/bin/python" -m pip install --no-deps --editable "$SOURCE_ROOT/dca"
        ;;
    3)
        prefix="$ENV_ROOT/legacy-tf115"
        create_environment "$prefix" "$BENCHMARK/envs/legacy-tf115.yaml" bin/python
        "$prefix/bin/python" -m pip install tensorflow==1.15.5 protobuf==3.20.3 numpy==1.18.5 pandas==1.3.5 \
            scipy==1.5.4 scikit-learn==0.24.2 phenograph==1.5.7
        # scScope has separate CPU/GPU packages. CPU is sufficient for import
        # and deterministic smoke tests; a runner may later use a GPU port.
        "$prefix/bin/python" -m pip install --no-deps --editable "$SOURCE_ROOT/scscope/scscope_cpu"
        ;;
    4)
        prefix="$ENV_ROOT/graphsc-py38"
        create_environment "$prefix" "$BENCHMARK/envs/graphsc-py38.yaml" bin/python
        "$MAMBA" install --yes --prefix "$prefix" "mkl=2023.2.0"
        "$prefix/bin/python" -m pip install graph-sc==0.0.3
        # graph-sc/Scanpy 1.5 predate current AnnData and Matplotlib. These
        # compatibility pins also repair the setuptools/distutils hook left by
        # graph-sc's strict setuptools==45 dependency.
        "$prefix/bin/python" -m pip install numpy==1.22.4 matplotlib==3.3.4 \
            anndata==0.7.8 setuptools==59.8.0
        ;;
esac
