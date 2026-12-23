#!/usr/bin/env bash
# One single-card Qwen3.5-2B actor, one stable scratch model path per experiment.
set -euo pipefail
if (( $# != 4 )) || [[ ! "$4" =~ ^[0-9]+$ || -z "$1" || -z "$2" || -z "$3" ]]; then
    echo "Usage: bash $0 ACTOR_DIR MERGED_HF_DIR EVAL_OUT_DIR GPU_INDEX" >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
actor=$(realpath -e -- "$1")
model=$(realpath -m -- "$2")
out=$(realpath -m -- "$3")
gpu=$4
[[ "$model" != "$out" && -s "$actor/model_world_size_1_rank_0.pt" ]] || exit 2
mkdir -p "$out"
exec 9>>"$out/eval.lock"
flock -n 9 || { echo "Evaluation already running in $out" >&2; exit 1; }
cd "$project"
source /data/xiyan.zhao/anaconda3/etc/profile.d/conda.sh
conda activate draftout
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
echo "$(date -Iseconds) GPU $gpu | $actor | $out"
CUDA_VISIBLE_DEVICES='' python -IB scripts/eval_ablation_verify.py merge "$actor" "$model" "$out" \
    2>&1 | tee -a "$out/merge.log"
python -B -m emotion_eval.infer --model "$model" --data-root "$project/../dataset" --output-dir "$out" \
    --datasets emoset emo8 --backend vllm --prompt-style draft_grpo --device cuda:0 \
    --dtype bfloat16 --batch-size 128 --max-new-tokens 1024 --min-pixels 65536 --max-pixels 262144 \
    --no-do-sample --presence-penalty 0 --repetition-penalty 1 --seed 42 --resume \
    2>&1 | tee -a "$out/gpu$gpu.log"
python -IB scripts/eval_ablation_verify.py results "$actor" "$model" "$out"
