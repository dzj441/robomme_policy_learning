#!/usr/bin/env bash
set -Eeuo pipefail

# ModelScope transfers on the Inspire clusters are faster and more reliable
# without the inherited notebook proxy.
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Download and install the public RoboMME training bundle on a fresh cluster.

Required:
  INSTALL_ROOT=/data/robomme_training

Typical fresh install:
  INSTALL_ROOT=/data/robomme_training \
  POLICY_REPO=/path/to/RoboMME_policy \
  bash scripts/setup_new_cluster_from_modelscope.sh

Modes:
  MODE=all               Download base dataset and accelerated supplement,
                         extract data/features, reconstruct cache, and link.
  MODE=accelerated-only  Download only accelerated_training/**, then reconstruct
                         and link. The base bundle/data must already exist.
  MODE=link-only         Do not download or extract; verify/reconstruct/link only.

Useful overrides:
  MODEL_ID, BUNDLE_DIR, DATASET_PATH, OPENPI_DATA_HOME,
  TRAINING_RUNS_ROOT, FRAME_CACHE_DIR, MAX_WORKERS, UNZIP_WORKERS,
  MODELSCOPE_BIN, VERIFY_BASE=1, VERIFY_SUPPLEMENT=0, EXTRACT_DATA=0,
  REMOVE_TRANSPORT_PARTS=1.
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ -z "${INSTALL_ROOT:-}" ]]; then
    echo "INSTALL_ROOT is required and must point to a data disk." >&2
    usage >&2
    exit 2
fi

MODEL_ID="${MODEL_ID:-dzjjzd/robomme-minimal-train-bundle}"
MODE="${MODE:-all}"
POLICY_REPO="${POLICY_REPO:-${REPO_ROOT}}"
BUNDLE_DIR="${BUNDLE_DIR:-${INSTALL_ROOT}/robomme-minimal-train-bundle}"
DATASET_PATH="${DATASET_PATH:-${INSTALL_ROOT}/robomme_preprocessed_data}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${INSTALL_ROOT}/openpi_data}"
TRAINING_RUNS_ROOT="${TRAINING_RUNS_ROOT:-${INSTALL_ROOT}/training_runs}"
FRAME_CACHE_DIR="${FRAME_CACHE_DIR:-${INSTALL_ROOT}/caches/frame_sampling_history_v1}"
MAX_WORKERS="${MAX_WORKERS:-8}"
UNZIP_WORKERS="${UNZIP_WORKERS:-8}"
VERIFY_BASE="${VERIFY_BASE:-0}"
VERIFY_SUPPLEMENT="${VERIFY_SUPPLEMENT:-1}"
EXTRACT_DATA="${EXTRACT_DATA:-1}"
REMOVE_TRANSPORT_PARTS="${REMOVE_TRANSPORT_PARTS:-0}"

case "${MODE}" in
    all|accelerated-only|link-only) ;;
    *)
        echo "MODE must be all, accelerated-only, or link-only (got ${MODE})." >&2
        exit 2
        ;;
esac

mkdir -p "${INSTALL_ROOT}" "${BUNDLE_DIR}"

find_modelscope() {
    if [[ -n "${MODELSCOPE_BIN:-}" ]]; then
        printf '%s\n' "${MODELSCOPE_BIN}"
    elif command -v modelscope >/dev/null 2>&1; then
        command -v modelscope
    elif command -v ms >/dev/null 2>&1; then
        command -v ms
    else
        echo "ModelScope CLI not found. Install modelscope or set MODELSCOPE_BIN." >&2
        exit 1
    fi
}

if [[ "${MODE}" != "link-only" ]]; then
    MODELSCOPE_CLI="$(find_modelscope)"
    download_args=(
        download "${MODEL_ID}"
        --repo-type model
        --local-dir "${BUNDLE_DIR}"
        --max-workers "${MAX_WORKERS}"
    )
    if [[ "${MODE}" == "accelerated-only" ]]; then
        download_args+=(--include 'accelerated_training/**' README.md)
    fi
    echo "Downloading ${MODEL_ID} (${MODE}); notebook proxies are unset."
    "${MODELSCOPE_CLI}" "${download_args[@]}"
fi

SUPPLEMENT_DIR="${BUNDLE_DIR}/accelerated_training"
FRAME_CACHE_SOURCE="${SUPPLEMENT_DIR}/frame_sampling_history_v1"
PALIGEMMA_SOURCE="${SUPPLEMENT_DIR}/openpi_data/big_vision/paligemma_tokenizer.model"
PALIGEMMA_SHA256="8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"
if [[ ! -f "${FRAME_CACHE_SOURCE}/SHA256SUMS" || ! -f "${PALIGEMMA_SOURCE}" ]]; then
    echo "Accelerated supplement is missing: ${SUPPLEMENT_DIR}" >&2
    exit 1
fi

if [[ "${VERIFY_SUPPLEMENT}" == "1" ]]; then
    echo "Verifying frame cache and PaliGemma tokenizer."
    (cd "${FRAME_CACHE_SOURCE}" && sha256sum -c SHA256SUMS)
    printf '%s  %s\n' "${PALIGEMMA_SHA256}" "${PALIGEMMA_SOURCE}" | sha256sum -c -
fi
if [[ "${VERIFY_BASE}" == "1" ]]; then
    echo "Verifying full base bundle (this reads hundreds of GiB)."
    (cd "${BUNDLE_DIR}" && sha256sum -c SHA256SUMS)
fi

extract_dataset() {
    local data_count feature_count setup_tmp part
    mkdir -p "${DATASET_PATH}/data" "${DATASET_PATH}/features" "${DATASET_PATH}/meta"
    data_count="$(find "${DATASET_PATH}/data" -maxdepth 1 -type f -name '*.pkl' 2>/dev/null | wc -l)"
    feature_count="$(find "${DATASET_PATH}/features" -maxdepth 1 -type d -name 'episode_*' 2>/dev/null | wc -l)"
    if [[ "${data_count}" == "476857" && "${feature_count}" == "1600" ]]; then
        echo "Dataset is already complete: ${DATASET_PATH}"
        return
    fi

    for required in data data_chunks features meta/stats.json; do
        if [[ ! -e "${BUNDLE_DIR}/${required}" ]]; then
            echo "Base bundle input is missing: ${BUNDLE_DIR}/${required}" >&2
            exit 1
        fi
    done
    setup_tmp="$(mktemp -d "${INSTALL_ROOT}/.robomme-setup.XXXXXX")"
    trap 'rm -rf -- "${setup_tmp}"' RETURN

    find "${BUNDLE_DIR}/data" -maxdepth 1 -type f -name 'part_*.zip' -print0 | \
        xargs -0 -r -P "${UNZIP_WORKERS}" -I{} unzip -qn "{}" -d "${DATASET_PATH}/data"

    for part in part_1.zip part_2.zip; do
        chunks=("${BUNDLE_DIR}/data_chunks/${part}.part-"*)
        if [[ ! -e "${chunks[0]}" ]]; then
            echo "Transport chunks are missing for ${part}." >&2
            exit 1
        fi
        cat "${chunks[@]}" > "${setup_tmp}/${part}"
        unzip -qn "${setup_tmp}/${part}" -d "${DATASET_PATH}/data"
    done

    find "${BUNDLE_DIR}/features" -maxdepth 1 -type f -name 'episode_*.zip' -print0 | \
        xargs -0 -r -P "${UNZIP_WORKERS}" -I{} unzip -qn "{}" -d "${DATASET_PATH}/features"
    cp -p "${BUNDLE_DIR}/meta/stats.json" "${DATASET_PATH}/meta/stats.json"
    rm -rf -- "${setup_tmp}"
    trap - RETURN

    data_count="$(find "${DATASET_PATH}/data" -maxdepth 1 -type f -name '*.pkl' | wc -l)"
    feature_count="$(find "${DATASET_PATH}/features" -maxdepth 1 -type d -name 'episode_*' | wc -l)"
    if [[ "${data_count}" != "476857" || "${feature_count}" != "1600" ]]; then
        echo "Dataset extraction is incomplete: data=${data_count}, features=${feature_count}." >&2
        exit 1
    fi
}

if [[ "${MODE}" == "all" && "${EXTRACT_DATA}" == "1" ]]; then
    extract_dataset
elif [[ ! -d "${DATASET_PATH}/data" || ! -d "${DATASET_PATH}/features" ]]; then
    echo "Dataset is not installed at ${DATASET_PATH}." >&2
    echo "Use MODE=all or point DATASET_PATH at an existing extraction." >&2
    exit 1
fi

reconstruct_frame_cache() {
    local source_dir parts expected_size actual_size temporary
    source_dir="${FRAME_CACHE_SOURCE}"
    parts="${source_dir}/image_emb_4x4.bf16.parts"
    expected_size=50390433792
    mkdir -p "${FRAME_CACHE_DIR}"

    for name in COMPLETE metadata.json pos_emb_4x4.f32 state_emb.f64 \
        episode_state_itemsize.u8 episode_offsets.i64; do
        if [[ ! -f "${source_dir}/${name}" ]]; then
            echo "Frame-cache payload is missing: ${source_dir}/${name}" >&2
            exit 1
        fi
        cp -p "${source_dir}/${name}" "${FRAME_CACHE_DIR}/${name}"
    done

    # The cache stores an absolute source path only as a safety guard. Rewrite
    # the installed copy after transport verification so a fresh cluster does
    # not fail merely because its data disk has a different mount point.
    python3 - "${FRAME_CACHE_DIR}/metadata.json" "${DATASET_PATH}" <<'PY'
import json
from pathlib import Path
import sys

metadata_path = Path(sys.argv[1])
dataset_path = Path(sys.argv[2]).resolve()
metadata = json.loads(metadata_path.read_text())
metadata["source_dataset"] = str(dataset_path)
temporary = metadata_path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
temporary.replace(metadata_path)
PY

    actual_size="$(stat -c '%s' "${FRAME_CACHE_DIR}/image_emb_4x4.bf16" 2>/dev/null || echo 0)"
    if [[ "${actual_size}" != "${expected_size}" ]]; then
        part_files=("${parts}/part-"*)
        if [[ ! -e "${part_files[0]}" ]]; then
            echo "Frame-cache transport parts are missing: ${parts}" >&2
            exit 1
        fi
        temporary="${FRAME_CACHE_DIR}/.image_emb_4x4.bf16.partial"
        echo "Reconstructing 50 GB frame-history image memmap."
        cat "${part_files[@]}" > "${temporary}"
        actual_size="$(stat -c '%s' "${temporary}")"
        if [[ "${actual_size}" != "${expected_size}" ]]; then
            echo "Reconstructed cache has ${actual_size} bytes; expected ${expected_size}." >&2
            exit 1
        fi
        mv "${temporary}" "${FRAME_CACHE_DIR}/image_emb_4x4.bf16"
    fi

    if [[ "${REMOVE_TRANSPORT_PARTS}" == "1" ]]; then
        echo "Removing verified transport chunks after reconstruction."
        find "${parts}" -maxdepth 1 -type f -name 'part-*' -delete
        rmdir "${parts}"
    fi
}

reconstruct_frame_cache

safe_link() {
    local target="$1" link="$2" resolved_target resolved_link
    if [[ ! -e "${target}" ]]; then
        echo "Cannot link missing target: ${target}" >&2
        exit 1
    fi
    mkdir -p "$(dirname -- "${link}")"
    if [[ -L "${link}" ]]; then
        resolved_target="$(readlink -f "${target}")"
        resolved_link="$(readlink -f "${link}")"
        if [[ "${resolved_target}" == "${resolved_link}" ]]; then
            return
        fi
    fi
    if [[ -e "${link}" || -L "${link}" ]]; then
        echo "Refusing to replace existing path: ${link}" >&2
        exit 1
    fi
    ln -s "${target}" "${link}"
}

mkdir -p \
    "${OPENPI_DATA_HOME}/openpi-assets/checkpoints" \
    "${TRAINING_RUNS_ROOT}/assets/mme_vla_suite/robomme" \
    "${TRAINING_RUNS_ROOT}/ckpts/mme_vla_suite"

safe_link "${BUNDLE_DIR}/checkpoints/pi05_base" \
    "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base"
safe_link "${SUPPLEMENT_DIR}/openpi_data/big_vision" \
    "${OPENPI_DATA_HOME}/big_vision"
safe_link "${BUNDLE_DIR}/training_assets/mme_vla_suite/robomme/norm_stats.json" \
    "${TRAINING_RUNS_ROOT}/assets/mme_vla_suite/robomme/norm_stats.json"

safe_link "${DATASET_PATH}" "${POLICY_REPO}/data/robomme_preprocessed_data"
safe_link "${OPENPI_DATA_HOME}" "${POLICY_REPO}/openpi_data"
safe_link "${TRAINING_RUNS_ROOT}/ckpts" "${POLICY_REPO}/runs/ckpts"
safe_link "${TRAINING_RUNS_ROOT}/assets/mme_vla_suite/robomme/norm_stats.json" \
    "${POLICY_REPO}/runs/assets/mme_vla_suite/robomme/norm_stats.json"

cat <<EOF

RoboMME training assets are ready.
  dataset:      ${DATASET_PATH}
  frame cache:  ${FRAME_CACHE_DIR}
  OpenPI home:  ${OPENPI_DATA_HOME}
  checkpoints:  ${TRAINING_RUNS_ROOT}/ckpts

Temporal/State training command:
  TRAIN_PYTHON=/path/to/robomme-vla/bin/python \\
  DATASET_PATH=${DATASET_PATH} \\
  ASSETS_BASE_DIR=${TRAINING_RUNS_ROOT}/assets \\
  CHECKPOINT_BASE_DIR=${TRAINING_RUNS_ROOT}/ckpts \\
  OPENPI_DATA_HOME=${OPENPI_DATA_HOME} \\
  ROBOMME_FRAME_SAMPLING_CACHE=${FRAME_CACHE_DIR} \\
  bash scripts/train_8h100_temporal_state.sh --overwrite
EOF
