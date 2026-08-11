#!/usr/bin/env bash
set -Eeuo pipefail

# Validate the new parameter tree and compiled train step before committing the
# H100 queue to the full run. The preflight writes only to node-local /tmp; the
# full 80k checkpoint remains on the shared training disk.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODULE_CONFIG="perceptual-temporal-state-modul"
FULL_EXP_NAME="${EXP_NAME:-${MODULE_CONFIG}_8h100_b64_fastio_seed42}"
PREFLIGHT_ROOT="${TEMPORAL_PREFLIGHT_ROOT:-/tmp/robomme-temporal-state-preflight}"

# train_8h100.sh resolves the checkpoint directory before it opens the log.
# On a fresh H100 node the node-local parent does not exist yet, and
# `readlink -f` therefore exits before any diagnostic reaches the run log.
mkdir -p \
    "${PREFLIGHT_ROOT}/ckpts" \
    "${PREFLIGHT_ROOT}/logs" \
    "${PREFLIGHT_ROOT}/wandb"

echo "Running temporal-state preflight before full training."
MME_VLA_TYPE="${MODULE_CONFIG}" \
EXP_NAME="${FULL_EXP_NAME}_preflight" \
FULL_STEPS="${PREFLIGHT_STEPS:-2}" \
CHECKPOINT_BASE_DIR="${PREFLIGHT_ROOT}/ckpts" \
LOG_DIR="${PREFLIGHT_ROOT}/logs" \
WANDB_DIR="${PREFLIGHT_ROOT}/wandb" \
bash scripts/train_8h100_fast.sh --overwrite

echo "Preflight passed; starting full temporal-state training."
MME_VLA_TYPE="${MODULE_CONFIG}" \
EXP_NAME="${FULL_EXP_NAME}" \
FULL_STEPS="${FULL_STEPS:-80000}" \
bash scripts/train_8h100_fast.sh "$@"
