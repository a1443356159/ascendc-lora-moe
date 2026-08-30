#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail

# Usage: start_moe_gmm_multilora.sh [npu_id] [port] [memory_utilization]
#        [lora_kernel] [moe_gmm_kernel] [profiler_dir]
readonly NPU_ID=${1:-2}
readonly PORT=${2:-8012}
readonly MEMORY_UTILIZATION=${3:-0.80}
readonly LORA_KERNEL=${4:-auto}
readonly MOE_GMM_KERNEL=${5:-legacy}
readonly PROFILER_DIR=${6:-}
readonly REPO_ROOT=/workspace/yyy/worktrees/vllm-ascend-moe-gmm
readonly VENV_ROOT=/workspace/yyy/envs/vllm-ascend-moe-gmm

case "${LORA_KERNEL}" in
  auto|grouped|legacy) ;;
  *)
    echo "LORA_KERNEL must be auto, grouped, or legacy" >&2
    exit 2
    ;;
esac

case "${MOE_GMM_KERNEL}" in
  auto|optimized|legacy) ;;
  *)
    echo "MOE_GMM_KERNEL must be auto, optimized, or legacy" >&2
    exit 2
    ;;
esac

# shellcheck disable=SC1091
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# shellcheck disable=SC1091
source /usr/local/Ascend/nnal/atb/set_env.sh

export PATH="${VENV_ROOT}/bin:/usr/local/Ascend/cann-9.0.0/tools/bisheng_compiler/bin:/usr/local/Ascend/cann-9.0.0/tools/bishengir/bin:/usr/local/bin:/usr/bin:/bin"
export TRITON_NPU_COMPILER_PATH=/usr/local/Ascend/cann-9.0.0/tools/bisheng_compiler/bin
export SOC_VERSION=ascend910b2
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256
export VLLM_ASCEND_LORA_KERNEL="${LORA_KERNEL}"
export VLLM_ASCEND_MOE_GMM_KERNEL="${MOE_GMM_KERNEL}"

PROFILER_ARGS=()
if [[ -n "${PROFILER_DIR}" ]]; then
  mkdir -p "${PROFILER_DIR}"
  PROFILER_ARGS=(
    --profiler-config
    "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFILER_DIR}\",\"torch_profiler_record_shapes\":true,\"torch_profiler_with_stack\":false,\"ignore_frontend\":true,\"delay_iterations\":2,\"max_iterations\":20}"
  )
fi

cd "${REPO_ROOT}"

exec "${VENV_ROOT}/bin/vllm" serve \
  /workspace/yyy/models/Qwen3-VL-30B-A3B-Instruct-w8a8 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --max-model-len 16640 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "${MEMORY_UTILIZATION}" \
  --limit-mm-per-prompt.video 0 \
  --compilation-config '{"cudagraph_specialize_lora": false}' \
  "${PROFILER_ARGS[@]}" \
  --enable-lora \
  --max-lora-rank 32 \
  --max-loras 8 \
  --lora-modules \
    lora_a=/workspace/yyy/loras/lora_a_spatial/adapter-last \
    lora_b=/workspace/yyy/loras/lora_b_perception/adapter-last \
    lora_c=/workspace/yyy/loras/lora_c_counting/epoch-2 \
    lora_d=/workspace/yyy/loras/lora_d_description_reasoning/epoch-2 \
    lora_e=/workspace/yyy/loras/lora_e_change/adapter-last
