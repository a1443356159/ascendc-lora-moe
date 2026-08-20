#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -eo pipefail

NPU_ID=${1:-2}
PORT=${2:-8012}
MEMORY_UTILIZATION=${3:-0.80}
LORA_KERNEL=${4:-auto}

case "${LORA_KERNEL}" in
  auto|grouped|legacy) ;;
  *)
    echo "LORA_KERNEL must be auto, grouped, or legacy" >&2
    exit 2
    ;;
esac

source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

export PATH=/workspace/yyy/envs/vllm-ascend-multilora/bin:/usr/local/Ascend/cann-9.0.0/tools/bisheng_compiler/bin:/usr/local/Ascend/cann-9.0.0/tools/bishengir/bin:/usr/local/bin:/usr/bin:/bin
export TRITON_NPU_COMPILER_PATH=/usr/local/Ascend/cann-9.0.0/tools/bisheng_compiler/bin
export SOC_VERSION=ascend910b2
export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES="${NPU_ID}"
export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:256
export VLLM_ASCEND_LORA_KERNEL="${LORA_KERNEL}"

cd /workspace/yyy/worktrees/vllm-ascend-multilora

exec /workspace/yyy/envs/vllm-ascend-multilora/bin/vllm serve \
  /workspace/yyy/models/Qwen3-VL-30B-A3B-Instruct-w8a8 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --trust-remote-code \
  --max-model-len 16640 \
  --max-num-batched-tokens 16384 \
  --gpu-memory-utilization "${MEMORY_UTILIZATION}" \
  --limit-mm-per-prompt.video 0 \
  --compilation-config '{"cudagraph_specialize_lora": false}' \
  --enable-lora \
  --max-lora-rank 32 \
  --max-loras 8 \
  --lora-modules \
    lora_a=/workspace/yyy/loras/lora_a_spatial/adapter-last \
    lora_b=/workspace/yyy/loras/lora_b_perception/adapter-last \
    lora_c=/workspace/yyy/loras/lora_c_counting/epoch-2 \
    lora_d=/workspace/yyy/loras/lora_d_description_reasoning/epoch-2 \
    lora_e=/workspace/yyy/loras/lora_e_change/adapter-last
