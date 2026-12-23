#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /data/xiyan.zhao/anaconda3/etc/profile.d/conda.sh
conda activate draftout
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
cd "$project_dir"
exec python -m emotion_eval.abstract_infer --resume --tie-policy first-column "$@"
