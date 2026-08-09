#!/usr/bin/env bash
set -Eeuo pipefail

# Stable high-throughput RoboMME training profile.  This keeps the numerical
# training configuration unchanged and only replaces the frame-history input
# path and the worker-to-parent batch transport.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

export ROBOMME_FRAME_SAMPLING_CACHE="${ROBOMME_FRAME_SAMPLING_CACHE:-/inspire/qb-ilm/project/semantic-visual-tokenizer/public/dzj/robomme_training/caches/frame_sampling_history_v1}"
export ROBOMME_SHARED_MEMORY_BATCHES=1
export ROBOMME_BATCH_SHM_ROOT="${ROBOMME_BATCH_SHM_ROOT:-/dev/shm}"

# Pin the configuration that produced the stable 1,001-step benchmark.
export BATCH_SIZE=64
export NUM_WORKERS=4
export FSDP_DEVICES=8
export SEED="${SEED:-42}"

# Failed experimental paths must never leak into the canonical run.
unset ROBOMME_THREAD_DATA_LOADER
unset ROBOMME_TORCH_SHARING_STRATEGY
unset ROBOMME_PREFETCH_FACTOR
unset ROBOMME_HISTORY_IO_THREADS

# Latency-hiding scheduling was worth only ~2.7%.  The stable profile removes
# that extra compiler variable and uses the default XLA schedule.
if [[ -n "${XLA_FLAGS:-}" && "${ALLOW_EXTERNAL_XLA_FLAGS:-0}" != "1" ]]; then
    echo "Ignoring inherited XLA_FLAGS for the stable fast profile: ${XLA_FLAGS}" >&2
    unset XLA_FLAGS
fi

if [[ ! -f "${ROBOMME_FRAME_SAMPLING_CACHE}/COMPLETE" ]]; then
    echo "Completed frame-sampling cache not found: ${ROBOMME_FRAME_SAMPLING_CACHE}" >&2
    exit 1
fi
if [[ ! -d "${ROBOMME_BATCH_SHM_ROOT}" || ! -w "${ROBOMME_BATCH_SHM_ROOT}" ]]; then
    echo "Batch shared-memory root is unavailable: ${ROBOMME_BATCH_SHM_ROOT}" >&2
    exit 1
fi

cd "${REPO_ROOT}"
exec bash scripts/train_8h100.sh full \
    --save-interval=10000 \
    --keep-period=10000 \
    "$@"
