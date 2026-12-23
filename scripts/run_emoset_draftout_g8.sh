#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1-}" in
  2b) export CUDA_VISIBLE_DEVICES=6 BATCH_SIZE=16 ;;
  4b) export CUDA_VISIBLE_DEVICES=6,7 BATCH_SIZE=8 ;;
  *) echo "请选择模型：2b 或 4b。" >&2; exit 2 ;;
esac
size="$1"
shift
epochs=2
if [[ "${1-}" == --64k ]]; then
  epochs=1
  shift
fi
mode="${1:-train}"
if (( $# > 1 )); then
  echo "只接受一个运行模式，请使用 --help 查看用法。" >&2
  exit 2
fi
case "$mode" in
  -h|--help)
    cat <<EOF
用法：bash scripts/run_emoset_draftout_${size}_g8.sh [--64k] [--check|--smoke|--resume]
Qwen3.5-${size^^} Draftout，物理 GPU $CUDA_VISIBLE_DEVICES。默认 lr=2e-6，shrink_min=0.1，OPSD_ALPHA=0.05。
每步 8 张图，每图 2 个 draft × 4 条续写，共 64 条回答；每卡微批 $BATCH_SIZE 条回答，累积 4 次。
--64k 训练 1 轮，到第 1,000 步保存并结束，共 64,000 条训练回答。默认训练 2 轮，两组输出分别保存。
--check 运行 CPU 预检。--smoke 在独立目录跑 21 步，覆盖 20 步预热后的首次 Draftout 更新。
--resume 从本模型、同一 OPSD_ALPHA 的 G=8 正式 checkpoint 续训。
EOF
    exit 0 ;;
  train|--check|--smoke|--resume) ;;
  *) echo "未知运行模式：$mode" >&2; exit 2 ;;
esac

alpha="${OPSD_ALPHA:-0.05}"
if [[ ! "$alpha" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
  echo "OPSD_ALPHA 需要非负数，例如 0.05 或 0。" >&2
  exit 2
fi

experiment="emoset_draftout_${size}_g8_2x4_alpha${alpha}"
if (( epochs == 1 )); then
  experiment+="_64k"
fi
output_dir="$project_dir/outputs/$experiment"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MODEL_PATH="${project_dir%/*}/model/Qwen3.5-${size^^}"
export ROLLOUT_N=8 GRADIENT_ACCUMULATION_STEPS=4
export DATA_DIR="$project_dir/outputs/emoset_grpo/data_draft_8k_seed42"
export HF_DATASETS_CACHE="$output_dir/cache/datasets"
export RAY_TMPDIR="${project_dir%/*}/.ray_g8_${size}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1

options=()
resume_mode=disable
case "$mode" in
  --check) options=(--check) ;;
  --smoke) options=(--smoke); experiment+="_smoke_$(date +%Y%m%d_%H%M%S)_$$" ;;
  --resume) resume_mode=auto ;;
esac
checkpoint_dir="$output_dir/checkpoints/$experiment"
if [[ "$mode" == --resume && ! -s "$checkpoint_dir/latest_checkpointed_iteration.txt" ]]; then
  echo "未找到此实验的 checkpoint 指针：$checkpoint_dir" >&2
  exit 1
fi
if [[ "$mode" != --check ]]; then
  mkdir -p "$output_dir/logs"
  log_file="$output_dir/logs/${experiment}_$(date +%Y%m%d_%H%M%S)_$$.log"
  export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
  exec > >(tee -a -- "$log_file") 2>&1
  echo "Qwen3.5-${size^^} Draftout G=8 | GPU $CUDA_VISIBLE_DEVICES | $log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" --draft-module2 "${options[@]}" \
  draft_grpo.num_drafts=2 draft_grpo.num_continuations_per_draft=4 \
  actor_rollout_ref.actor.optim.lr=2.0e-6 actor_rollout_ref.actor.loss_agg_mode=token-mean \
  "draft_grpo.opsd_alpha=$alpha" "trainer.experiment_name=$experiment" \
  "trainer.total_epochs=$epochs" \
  "trainer.default_local_dir=$checkpoint_dir" "trainer.resume_mode=$resume_mode" \
  +ray_kwargs.ray_init.address=local ray_kwargs.ray_init.num_cpus=16 \
  "data.cache_dir=$output_dir/cache/verl"
