#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# Preserve the evaluator's working directory and relative --model-dir.
export PYTHONDONTWRITEBYTECODE=1
# launch.py selects wave=3 for TP2 and wave=1 otherwise.
export H3_WAVE_WAIT_MS="${H3_WAVE_WAIT_MS-${H3_WAIT_MS-250}}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export H3_PAIR_TEXT="${H3_PAIR_TEXT-1}"
export H3_TEXT_FUSION="${H3_TEXT_FUSION:-1}"
export H3_M12_FA="${H3_M12_FA:-1}"
export H3_M12_MODE="${H3_M12_MODE:-35124}"
export H3_VAE_SWIGLU="${H3_VAE_SWIGLU:-1}"
export H3_SHM_RING="${H3_SHM_RING:-1}"
export H3_SMART_WAIT="${H3_SMART_WAIT:-1}"
export H3_PAIR_WAIT_MS="${H3_PAIR_WAIT_MS:-0}"
export H3_FULL_WAIT="${H3_FULL_WAIT:-1}"
export H3_P2P_GATE="${H3_P2P_GATE:-1}"
export H3_ASCENDC_GATE_P2P="${H3_ASCENDC_GATE_P2P:-1}"
export H3_PEER_HBM="${H3_PEER_HBM:-1}"
export H3_CATLASS_OUT_FC2="${H3_CATLASS_OUT_FC2:-1}"
export H3_STRASSEN_FC1="${H3_STRASSEN_FC1:-1}"
export H3_TEXT_GRAPH="${H3_TEXT_GRAPH:-1}"
export H3_STAGE_TIME="${H3_STAGE_TIME:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_TARGET_DEVICE=npu VLLM_TARGET_DEVICE=npu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
exec "${PYTHON:-python3}" "$root/launch.py" "$@"
