#!/usr/bin/env bash

set -euo pipefail

ROOT=${SCSCALE_PROJECT:?Set SCSCALE_PROJECT}
STORE="$ROOT/singlecell_representation_models"
SOURCE="$STORE/sources"
ENV_ROOT="$STORE/environments"
MODERN=${SCSCALE_MODERN_ENV:?Set SCSCALE_MODERN_ENV}
mkdir -p "$ENV_ROOT" "$STORE/download_logs"

make_venv() {
  local prefix=$1
  if [[ ! -x "$prefix/bin/python" ]]; then
    "$MODERN/bin/python" -m venv --system-site-packages "$prefix"
  fi
  "$prefix/bin/python" -m pip install --upgrade pip setuptools wheel
}

case "${SETUP_TASK:?Set SETUP_TASK}" in
  0)
    prefix="$ENV_ROOT/foundation-classic-py311"
    make_venv "$prefix"
    "$prefix/bin/python" -m pip install accelerate==0.24.0 einops local-attention requests
    ;;
  1)
    prefix="$ENV_ROOT/foundation-state-py311"
    make_venv "$prefix"
    # PyTorch 2.13 currently resolves to a CUDA 13 build requiring a newer
    # driver than the cluster's 12.9 driver. STATE only requires torch>=2.7;
    # 2.8 is supported by both the checkpoint code and the installed driver.
    "$prefix/bin/python" -m pip install --upgrade "torch==2.8.0"
    "$prefix/bin/python" -m pip install --upgrade --editable "$SOURCE/state"
    ;;
  2)
    prefix="$ENV_ROOT/foundation-scprint2-py311"
    make_venv "$prefix"
    "$prefix/bin/python" -m pip install --upgrade --editable "$SOURCE/scprint2"
    ;;
  3)
    prefix="$ENV_ROOT/foundation-transcriptformer-py311"
    make_venv "$prefix"
    "$prefix/bin/python" -m pip install --upgrade --editable "$SOURCE/transcriptformer"
    "$prefix/bin/python" -m pip install "zarr<3"
    ;;
  4)
    prefix="$ENV_ROOT/foundation-tahoe-x1-py311"
    make_venv "$prefix"
    # The package's [gpu] dependency forces a source build of FlashAttention.
    # Inference uses the numerically equivalent PyTorch SDPA kernel instead, so
    # install the runtime interfaces without that optional compiled extension.
    # llm-foundry 0.17 still imports pkg_resources, removed in setuptools 81.
    "$prefix/bin/python" -m pip install "setuptools<81" omegaconf safetensors "antlr4-python3-runtime==4.9.3" boto3 "mosaicml-streaming>=0.11,<0.12" py-cpuinfo psutil "mosaicml>=0.28,<0.29" datasets \
      gitpython beautifulsoup4 accelerate einops mlflow onnx onnxruntime sentencepiece slack-sdk tenacity typer
    "$prefix/bin/python" -m pip install "llm-foundry==0.17.1" --no-deps
    "$prefix/bin/python" -m pip install --no-deps --editable "$SOURCE/tahoe_x1"
    ;;
  5)
    prefix="$ENV_ROOT/foundation-cellplm-py311"
    make_venv "$prefix"
    # pydance is not imported by CellPLM inference and pulls the legacy
    # louvain extension, which does not build on this cluster's Python 3.11.
    "$prefix/bin/python" -m pip install einops torchmetrics hdf5plugin mygene
    "$prefix/bin/python" -m pip install --no-deps --editable "$SOURCE/cellplm"
    ;;
  6)
    prefix="$ENV_ROOT/foundation-nicheformer-py311"
    make_venv "$prefix"
    "$prefix/bin/python" -m pip install session-info pyensembl==2.3.13 pytorch-lightning transformers
    "$prefix/bin/python" -m pip install --no-deps --editable "$SOURCE/nicheformer"
    ;;
esac

echo "foundation environment task ${SETUP_TASK:?Set SETUP_TASK} complete"
