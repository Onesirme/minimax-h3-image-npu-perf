#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Preserve the evaluator's working directory and relative --model-dir.
export PYTHONDONTWRITEBYTECODE=1
# launch.py selects wave=3 for TP2 and wave=1 otherwise.
export H3_WAVE_WAIT_MS="${H3_WAVE_WAIT_MS-${H3_WAIT_MS-250}}"
export H3_PAIR_TEXT="${H3_PAIR_TEXT-1}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_TARGET_DEVICE=npu VLLM_TARGET_DEVICE=npu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
exec "${PYTHON:-python3}" "$root/launch.py" "$@"
