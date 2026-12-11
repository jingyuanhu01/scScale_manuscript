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
