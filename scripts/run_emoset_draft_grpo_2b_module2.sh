#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
alpha="${OPSD_ALPHA:-0.05}"
mode="${1:-train}"
if (( $# > 1 )); then
  echo "只接受一个运行模式，请使用 --help 查看用法。" >&2
  exit 2
fi
case "$mode" in
  -h|--help)
    cat <<'EOF'
用法：bash scripts/run_emoset_draft_grpo_2b_module2.sh [--check|--smoke|--resume]
Qwen3.5-2B，默认物理 GPU 4，可用 DRAFT_GPU=7 指定单卡。lr=2e-6，shrink_min=0.1，OPSD_ALPHA 默认 0.05。
每步 8 张图，每图 2 个 draft × 2 条续写。单卡微批 16 条回答，累积 2 次。
--check 运行 CPU 预检。--smoke 在独立目录运行 21 步，覆盖模块二的第一步。
--resume 从同一 alpha 的最新正式 checkpoint 续训。OPSD_ALPHA=0 可运行模块一对照。
EOF
    exit 0 ;;
  train|--check|--smoke|--resume) ;;
  *) echo "未知模式 $mode，请使用 --help 查看用法。" >&2; exit 2 ;;
esac
if [[ ! "$alpha" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
  echo "OPSD_ALPHA 需要非负数，例如 0.05 或 0。" >&2
  exit 2
fi

if [[ ! "${DRAFT_GPU:-4}" =~ ^[0-9]+$ ]]; then
  echo "DRAFT_GPU 需要单个物理 GPU 编号。" >&2
  exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${DRAFT_GPU:-4}"
export MODEL_PATH="${project_dir%/*}/model/Qwen3.5-2B"
export BATCH_SIZE=16 GRADIENT_ACCUMULATION_STEPS=2 ROLLOUT_N=4
export DATA_DIR="$project_dir/outputs/emoset_grpo/data_draft_8k_seed42"
export RAY_TMPDIR="${project_dir%/*}/.ray_d2m"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1

output_dir="$project_dir/outputs/emoset_draft_grpo_2b_module2"
experiment="emoset_draft_grpo_2b_module2_alpha${alpha}"
export HF_DATASETS_CACHE="$output_dir/cache/datasets"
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
  echo "Qwen3.5-2B | GPU $CUDA_VISIBLE_DEVICES | $log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" --draft-module2 "${options[@]}" \
  actor_rollout_ref.actor.optim.lr=2.0e-6 actor_rollout_ref.actor.loss_agg_mode=token-mean \
  "draft_grpo.opsd_alpha=$alpha" "trainer.experiment_name=$experiment" \
  "trainer.default_local_dir=$checkpoint_dir" "trainer.resume_mode=$resume_mode" \
  +ray_kwargs.ray_init.address=local ray_kwargs.ray_init.num_cpus=16 \
  "data.cache_dir=$output_dir/cache/verl"
