#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /data/xiyan.zhao/anaconda3/etc/profile.d/conda.sh
conda activate draftout

# This vLLM version expects numeric CUDA_VISIBLE_DEVICES entries.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1

cd "$project_dir"
exec python -m emotion_eval.infer \
  --model "${MODEL_PATH:-/data/xiyan.zhao/work/model/Qwen3.5-2B-GRPO-step2000}" \
  --data-root /data/xiyan.zhao/work/dataset \
  --output-dir "${OUTPUT_DIR:-$project_dir/outputs/emoset_grpo/evaluation/step2000}" \
  --datasets emoset emotion6 emo8 \
  --backend vllm --prompt-style grpo --device cuda:0 --dtype bfloat16 \
  --batch-size "${BATCH_SIZE:-128}" --max-new-tokens 1024 \
  --min-pixels 65536 --max-pixels 262144 \
  --no-do-sample --presence-penalty 0 --repetition-penalty 1 --seed 42 \
  --resume "$@"
