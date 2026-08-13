#!/usr/bin/env bash
set -Eeuo pipefail

# XLA/NCCL fatal errors can otherwise emit tens-of-gigabytes core files onto the
# shared repository filesystem.
ulimit -c 0

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/train_8h100.sh [full|smoke] [extra training arguments]

Modes:
  full   Run the 80,000-step training job (default).
  smoke  Optionally run a new 50-step diagnostic job.

Useful environment overrides:
  EXP_NAME, SMOKE_STEPS, FULL_STEPS, BATCH_SIZE, NUM_WORKERS,
  FSDP_DEVICES, SEED, LOG_DIR, LOG_FILE, TRAIN_PYTHON, REQUIRE_H100,
  ROBOMME_FRAME_SAMPLING_CACHE, ROBOMME_HISTORY_IO_MODE.

Examples:
  bash scripts/train_8h100.sh smoke
  EXP_NAME=perceptual-framesamp-modul_8h100_b64_seed42 \
    bash scripts/train_8h100.sh full

Extra arguments are appended last. For an intentional restart, for example:
  bash scripts/train_8h100.sh full --overwrite
EOF
}

case "${1:-full}" in
    -h|--help)
        usage
        exit 0
        ;;
    smoke|full)
        RUN_MODE="${1:-full}"
        if [[ $# -gt 0 ]]; then
            shift
        fi
        ;;
    *)
        echo "Unknown mode: $1" >&2
        usage >&2
        exit 2
        ;;
esac

cd "${REPO_ROOT}"

MME_VLA_TYPE="${MME_VLA_TYPE:-perceptual-framesamp-modul}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
FSDP_DEVICES="${FSDP_DEVICES:-8}"
SEED="${SEED:-42}"

if [[ "${RUN_MODE}" == "smoke" ]]; then
    NUM_TRAIN_STEPS="${SMOKE_STEPS:-50}"
    UTC_STAMP="$(date -u +%Y%m%d_%H%M%S)"
    EXP_NAME="${EXP_NAME:-${MME_VLA_TYPE}_8h100_smoke_${UTC_STAMP}}"
else
    NUM_TRAIN_STEPS="${FULL_STEPS:-80000}"
    EXP_NAME="${EXP_NAME:-${MME_VLA_TYPE}_8h100_b64_seed42}"
fi

if [[ "${FSDP_DEVICES}" != "8" && "${ALLOW_FSDP_CHANGE:-0}" != "1" ]]; then
    echo "Refusing FSDP_DEVICES=${FSDP_DEVICES}: the equivalent baseline uses 8." >&2
    echo "Set ALLOW_FSDP_CHANGE=1 for a deliberate 1/2/4/8-way FSDP experiment." >&2
    exit 2
fi
if [[ "${FSDP_DEVICES}" != "1" && "${FSDP_DEVICES}" != "2" && \
      "${FSDP_DEVICES}" != "4" && "${FSDP_DEVICES}" != "8" ]]; then
    echo "FSDP_DEVICES must be one of 1, 2, 4, or 8 (got ${FSDP_DEVICES})." >&2
    exit 2
fi

if [[ "${BATCH_SIZE}" != "64" && "${ALLOW_BATCH_CHANGE:-0}" != "1" ]]; then
    echo "Refusing batch size ${BATCH_SIZE}: initial H100 migration keeps global batch 64." >&2
    echo "Set ALLOW_BATCH_CHANGE=1 only for a deliberate scaling experiment." >&2
    exit 2
fi

DATASET_PATH="${DATASET_PATH:-${REPO_ROOT}/data/robomme_preprocessed_data}"
ASSETS_BASE_DIR="${ASSETS_BASE_DIR:-${REPO_ROOT}/runs/assets}"
CHECKPOINT_BASE_DIR="${CHECKPOINT_BASE_DIR:-${REPO_ROOT}/runs/ckpts}"
OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${REPO_ROOT}/openpi_data}"
export OPENPI_DATA_HOME

for required_path in \
    "${DATASET_PATH}/data" \
    "${DATASET_PATH}/features" \
    "${ASSETS_BASE_DIR}/mme_vla_suite/robomme/norm_stats.json" \
    "${OPENPI_DATA_HOME}/openpi-assets/checkpoints/pi05_base/params"; do
    if [[ ! -e "${required_path}" ]]; then
        echo "Required training input is missing: ${required_path}" >&2
        exit 1
    fi
done

SHARED_ENV_PYTHON="$(dirname -- "${REPO_ROOT}")/miniconda3/envs/robomme-vla/bin/python"
if [[ -n "${TRAIN_PYTHON:-}" ]]; then
    PYTHON_BIN="${TRAIN_PYTHON}"
elif [[ -x "${SHARED_ENV_PYTHON}" ]]; then
    PYTHON_BIN="${SHARED_ENV_PYTHON}"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "No Python interpreter found. Set TRAIN_PYTHON to the training environment." >&2
    exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "TRAIN_PYTHON is not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

# Keep all generated logs and W&B offline runs on the large shared training disk.
RESOLVED_CKPT_DIR="$(readlink -f "${CHECKPOINT_BASE_DIR}")"
TRAIN_RUNS_ROOT="$(dirname -- "${RESOLVED_CKPT_DIR}")"
LOG_DIR="${LOG_DIR:-${TRAIN_RUNS_ROOT}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${EXP_NAME}.log}"
mkdir -p "${LOG_DIR}" "${TRAIN_RUNS_ROOT}/wandb" \
    "${TRAIN_RUNS_ROOT}/wandb-cache" "${TRAIN_RUNS_ROOT}/wandb-config"

exec > >(tee -a "${LOG_FILE}") 2>&1

export WANDB_MODE="offline"
export WANDB_DIR="${WANDB_DIR:-${TRAIN_RUNS_ROOT}/wandb}"
export WANDB_CACHE_DIR="${WANDB_CACHE_DIR:-${TRAIN_RUNS_ROOT}/wandb-cache}"
export WANDB_CONFIG_DIR="${WANDB_CONFIG_DIR:-${TRAIN_RUNS_ROOT}/wandb-config}"
unset WANDB_API_KEY || true

export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
# Eight-way NCCL needs substantially more non-XLA CUDA memory than the former
# four-GPU job. Leave roughly 10 GiB per H100 outside the JAX preallocation pool.
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.88}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# The container currently exports a Python-3.10 torch library into every shell.
# It is ABI-incompatible with the shared Python-3.11 environment, so retain the
# useful CUDA/driver paths but remove foreign torch and torch_tensorrt entries.
SANITIZED_LD_LIBRARY_PATH=""
IFS=':' read -r -a LD_PATH_PARTS <<< "${LD_LIBRARY_PATH:-}"
for ld_path in "${LD_PATH_PARTS[@]}"; do
    [[ -z "${ld_path}" ]] && continue
    case "${ld_path}" in
        */site-packages/torch/lib|*/site-packages/torch_tensorrt/lib|\
        */dist-packages/torch/lib|*/dist-packages/torch_tensorrt/lib)
            continue
            ;;
    esac
    SANITIZED_LD_LIBRARY_PATH="${SANITIZED_LD_LIBRARY_PATH:+${SANITIZED_LD_LIBRARY_PATH}:}${ld_path}"
done
unset LD_LIBRARY_PATH

# Prefer CUDA runtime libraries shipped with the active Python environment. This
# avoids the libnvJitLink mismatch seen when a host CUDA installation wins first.
NVIDIA_PYTHON_LIBS="$("${PYTHON_BIN}" - <<'PY'
import glob
import os
import site

paths = []
for base in site.getsitepackages():
    paths.extend(glob.glob(os.path.join(base, "nvidia", "*", "lib")))
print(":".join(path for path in paths if os.path.isdir(path)))
PY
)"
if [[ -n "${NVIDIA_PYTHON_LIBS}${SANITIZED_LD_LIBRARY_PATH}" ]]; then
    export LD_LIBRARY_PATH="${NVIDIA_PYTHON_LIBS}${NVIDIA_PYTHON_LIBS:+${SANITIZED_LD_LIBRARY_PATH:+:}}${SANITIZED_LD_LIBRARY_PATH}"
fi

echo "Run mode:            ${RUN_MODE}"
echo "Experiment:          ${EXP_NAME}"
echo "Repository:          ${REPO_ROOT}"
echo "Git commit:          $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Dataset:             ${DATASET_PATH}"
echo "Checkpoint root:     ${CHECKPOINT_BASE_DIR}"
echo "Log:                 ${LOG_FILE}"
echo "W&B mode/directory:  ${WANDB_MODE} / ${WANDB_DIR}"
echo "Python:              ${PYTHON_BIN}"
echo "Steps:               ${NUM_TRAIN_STEPS}"
echo "Global batch:        ${BATCH_SIZE}"
echo "Workers:             ${NUM_WORKERS}"
echo "FSDP devices:        ${FSDP_DEVICES}"
echo "Seed:                ${SEED}"
echo "Frame cache:         ${ROBOMME_FRAME_SAMPLING_CACHE:-disabled}"
echo "History I/O mode:    ${ROBOMME_HISTORY_IO_MODE:-per-sample}"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.used,memory.free,driver_version \
        --format=csv,noheader
fi

# This check executes on the H100 node. It rejects CPU fallback, a partial GPU
# allocation, and (by default) any accelerator model other than H100.
XLA_PYTHON_CLIENT_PREALLOCATE=false "${PYTHON_BIN}" - <<'PY'
import os

import jax
import jax.numpy as jnp

devices = jax.devices()
print("JAX version:", jax.__version__)
print("JAX devices:", devices)

if len(devices) != 8:
    raise SystemExit(f"Expected exactly 8 JAX devices, found {len(devices)}")
if any(device.platform != "gpu" for device in devices):
    raise SystemExit(f"JAX did not select GPU for every device: {devices}")

require_h100 = os.environ.get("REQUIRE_H100", "1").lower() not in {"0", "false", "no"}
if require_h100:
    wrong_kind = [device.device_kind for device in devices if "H100" not in device.device_kind.upper()]
    if wrong_kind:
        raise SystemExit(f"Expected 8 H100 GPUs, found non-H100 devices: {wrong_kind}")

result = jax.pmap(lambda value: value + 1)(jnp.arange(8))
result.block_until_ready()
print("8-device JAX pmap smoke test passed:", result)
PY

echo "Starting training at $(date -u --iso-8601=seconds)"

exec "${PYTHON_BIN}" scripts/train_full.py mme_vla_suite \
    --exp-name="${EXP_NAME}" \
    --batch-size="${BATCH_SIZE}" \
    --num-workers="${NUM_WORKERS}" \
    --fsdp-devices="${FSDP_DEVICES}" \
    --num-train-steps="${NUM_TRAIN_STEPS}" \
    --seed="${SEED}" \
    --dataset-path="${DATASET_PATH}" \
    --assets-base-dir="${ASSETS_BASE_DIR}" \
    --checkpoint-base-dir="${CHECKPOINT_BASE_DIR}" \
    --model.use_history \
    --model.history_config="${MME_VLA_TYPE}.yaml" \
    "$@"
