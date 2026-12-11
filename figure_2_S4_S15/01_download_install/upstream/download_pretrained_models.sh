#!/usr/bin/env bash

set -uo pipefail

MODEL_ROOT=${SCSCALE_PROJECT:?Set SCSCALE_PROJECT}/singlecell_representation_models
CHECKPOINT_ROOT="$MODEL_ROOT/checkpoints"

mkdir -p "$CHECKPOINT_ROOT"

fetch() {
    local url=$1
    local destination=$2
    local expected_sha256=${3:-}
    local partial="${destination}.part"

    mkdir -p "$(dirname "$destination")"
    if [[ -s "$destination" ]]; then
        if [[ -z "$expected_sha256" ]] || printf '%s  %s\n' "$expected_sha256" "$destination" | sha256sum --check --status; then
            printf 'READY\t%s\n' "$destination"
            return 0
        fi
        printf 'HASH_MISMATCH\t%s\n' "$destination" >&2
        return 1
    fi

    # A previous job may have completed the byte transfer but stopped before
    # atomic finalization (for example, during checksum verification).
    if [[ -n "$expected_sha256" && -s "$partial" ]] && \
       printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check --status; then
        mv "$partial" "$destination"
        printf 'RECOVERED\t%s\n' "$destination"
        return 0
    fi

    curl --location --fail --retry 8 --retry-delay 5 --connect-timeout 30 \
        --continue-at - --output "$partial" "$url" || return 1
    if [[ -n "$expected_sha256" ]]; then
        printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check --status || return 1
    fi
    mv "$partial" "$destination"
    printf 'DOWNLOADED\t%s\n' "$destination"
}

fetch_parallel() {
    local url=$1
    local destination=$2
    local expected_sha256=$3
    local expected_size=$4
    local partial="${destination}.part"

    mkdir -p "$(dirname "$destination")"
    if [[ -s "$destination" && $(stat -c '%s' "$destination") -eq $expected_size ]] && \
       printf '%s  %s\n' "$expected_sha256" "$destination" | sha256sum --check --status; then
        printf 'READY\t%s\n' "$destination"
        return 0
    fi
    if [[ -s "$partial" && $(stat -c '%s' "$partial") -eq $expected_size ]] && \
       printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check --status; then
        mv "$partial" "$destination"
        printf 'RECOVERED\t%s\n' "$destination"
        return 0
    fi

    aria2c --continue=true --allow-overwrite=true --auto-file-renaming=false \
        --file-allocation=none --max-connection-per-server=16 --split=16 \
        --min-split-size=16M --summary-interval=30 --max-tries=0 \
        --retry-wait=2 --timeout=30 \
        --dir="$(dirname "$partial")" --out="$(basename "$partial")" \
        "$url" || return 1
    printf '%s  %s\n' "$expected_sha256" "$partial" | sha256sum --check --status || return 1
    mv "$partial" "$destination"
    printf 'DOWNLOADED\t%s\n' "$destination"
}

download_state() {
    local base=https://huggingface.co/arcinstitute/SE-600M/resolve/5a9a80f44f7ce32ce57059933ef0d735d7c10ce5
    local out="$CHECKPOINT_ROOT/state_se600m"
    local license_out="$MODEL_ROOT/licenses/state_se600m"
    fetch "$base/config.yaml" "$out/config.yaml" || return 1
    fetch "$base/LICENSE.md" "$license_out/LICENSE.md" || return 1
    fetch "$base/MODEL_LICENSE.md" "$license_out/MODEL_LICENSE.md" || return 1
    fetch "$base/MODEL_ACCEPTABLE_USE_POLICY.md" "$license_out/MODEL_ACCEPTABLE_USE_POLICY.md" || return 1
    fetch "$base/protein_embeddings.pt" "$out/protein_embeddings.pt" a210e1cc7901513999b2bca3836ba9e2f203cd008be4e9a9d6412a2267de9748 || return 1
    fetch_parallel "$base/se600m_epoch16.ckpt" "$out/se600m_epoch16.ckpt" b49bab144471f3b9318e1a661fb7b78bfa5110b500aee5c89d660f5f5927b7a5 11548282659 || return 1
}

download_scprint2() {
    fetch https://huggingface.co/jkobject/scPRINT/resolve/8e1ad1a1bc40c1fc2f4f1700fe27923eea9a2bed/small-v2.ckpt \
        "$CHECKPOINT_ROOT/scprint2/small-v2.ckpt" \
        2b586c144cf9a1f638b4b3e803554ebf6ce389f81c5f34179288a970addfd822
}

download_tahoe_x1() {
    local base=https://huggingface.co/tahoebio/Tahoe-x1/resolve/d218a580b9c2500ae9dfc8367a398545e6f017a8/70m-model
    local out="$CHECKPOINT_ROOT/tahoe_x1_70m"
    fetch "$base/model.safetensors" "$out/model.safetensors" ee1cdfa841066b9bce9c3705b112b17a2b459750d20696cbfedc6a3c397686c9 || return 1
    fetch "$base/collator_config.yml" "$out/collator_config.yml" || return 1
    fetch "$base/model_config.yml" "$out/model_config.yml" || return 1
    fetch "$base/vocab.json" "$out/vocab.json" || return 1
}

download_transcriptformer() {
    local out="$CHECKPOINT_ROOT/transcriptformer"
    local archive="$out/tf_sapiens.tar.gz"
    mkdir -p "$out"
    fetch https://czi-transcriptformer.s3.amazonaws.com/weights/tf_sapiens.tar.gz "$archive" || return 1
    tar -tzf "$archive" >/dev/null || return 1
    if [[ ! -s "$out/tf_sapiens/model_weights.pt" || $(stat -c '%s' "$out/tf_sapiens/model_weights.pt") -ne 1719542526 ]]; then
        tar -xzf "$archive" -C "$out" || return 1
    fi
    sha256sum "$archive" > "$archive.sha256" || return 1
}

download_cellplm() {
    local out="$CHECKPOINT_ROOT/cellplm"
    local archive="$out/cellplm_checkpoints.zip"
    local selected="$out/20231027_85M"
    mkdir -p "$out"
    fetch 'https://www.dropbox.com/scl/fo/i5rmxgtqzg7iykt2e9uqm/h?rlkey=o8hi0xads9ol07o48jdityzv1&dl=1' "$archive" || return 1
    sha256sum "$archive" > "$archive.sha256" || return 1
    mkdir -p "$selected"
    # Dropbox's generated archive has overlapping directory entries that trigger
    # unzip's zip-bomb heuristic. The central directory was audited separately;
    # extract only the two explicit, uncompressed representation-model files.
    if [[ ! -s "$selected/20231027_85M.best.ckpt" || $(stat -c '%s' "$selected/20231027_85M.best.ckpt") -ne 906500243 ]]; then
        UNZIP_DISABLE_ZIPBOMB_DETECTION=TRUE unzip -jo "$archive" \
            ckpt/20231027_85M.best.ckpt ckpt/20231027_85M.config.json \
            -d "$selected" || return 1
    fi
}

download_nicheformer() {
    local base=https://huggingface.co/theislab/Nicheformer/resolve/0ba4ba162f9ad3d6c8b713761954c31be2fa69ed
    local out="$CHECKPOINT_ROOT/nicheformer"
    fetch "$base/model.safetensors" "$out/model.safetensors" 65fff02ac9bdd978cbb06b158a60d94ec59a96f30e706aed2c56d213d582e603 || return 1
    fetch "$base/model.h5ad" "$out/model.h5ad" a2658657dd9131c905dffe71e5d67c98accfde00f1b4bdf9d26fe3701b516322 || return 1
    fetch "$base/config.json" "$out/config.json" || return 1
    fetch "$base/vocab.json" "$out/vocab.json" || return 1
    fetch "$base/configuration_nicheformer.py" "$out/configuration_nicheformer.py" || return 1
    fetch "$base/modeling_nicheformer.py" "$out/modeling_nicheformer.py" || return 1
    fetch "$base/tokenization_nicheformer.py" "$out/tokenization_nicheformer.py" || return 1
    fetch "$base/masking.py" "$out/masking.py" || return 1
    fetch "$base/__init__.py" "$out/__init__.py" || return 1
    fetch "$base/LICENSE" "$out/LICENSE" || return 1
}

declare -a pids=()
declare -a names=()
for name in state scprint2 transcriptformer cellplm nicheformer; do
    "download_${name}" &
    pids+=("$!")
    names+=("$name")
done

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        printf 'MODEL_READY\t%s\n' "${names[$i]}"
    else
        printf 'MODEL_FAILED\t%s\n' "${names[$i]}" >&2
        failed=1
    fi
done

exit "$failed"
