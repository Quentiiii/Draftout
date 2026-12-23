#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$project_dir/outputs/emoset_draft_grpo_emor3_aligned/cache/datasets}"
# Use the data partition; reserve room for Ray's session/socket suffix (<107 bytes).
export RAY_TMPDIR="${RAY_TMPDIR:-/data/xiyan.zhao/work/.ray_de}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1

mode=()
case "${1-}" in
  --help|-h)
    cat <<'EOF'
用法：bash scripts/run_emoset_draft_grpo_emor3_aligned.sh [--prepare-only|--check|--smoke] [Hydra overrides...]
  Draft GRPO 使用原版 EMO-R3 的训练参数，保留 Draft prompt、20 步预热和 2×2 分支方法。
  默认物理 GPU 2、原版 Qwen3.5-2B；8,000 张训练图、256 张验证图。
  微批 16 回答 × 梯度累积 2、每图 4 条完整回答；每步 8 图，共 2 epochs / 2,000 steps（含预热）。
  lr=2e-6、weight_decay=0.01、KL loss=0.01、PPO clip=0.2/0.3、dual clip=3。
  token-mean loss、fused AdamW、FSDP1，参数/归约/buffer 均为 BF16。
  使用独立 actor old log-prob 前向；训练仍采用 Draft 分段 advantage、EMA 收缩和原奖励规则。
  开启 FULL_DECODE_ONLY CUDA Graph；按原版 EMO-R3 关闭前缀缓存；vLLM 显存比例 0.35。
  每 25 步验证/保存；验证 temperature=0.6、top_p=0.95、n=1、batch=64。
  默认从原模型开始；已有 checkpoint 时拒绝覆盖，续跑请追加 trainer.resume_mode=auto。
  独立输出：outputs/emoset_draft_grpo_emor3_aligned/{checkpoints,logs,cache}；逐步分支记录在 checkpoint 目录的 rollout/。
  --check：仅 CPU 预检；--prepare-only：只准备 Draft 数据。
  --smoke：独立目录执行 21 步（20 步预热 + 1 步 Draft），需要 GPU。
  支持 CUDA_VISIBLE_DEVICES(单卡)、BATCH_SIZE、GRADIENT_ACCUMULATION_STEPS、MODEL_PATH、PYTHON_BIN。
  ROLLOUT_N 固定为 4；可用 DRAFT_EMOR3_TRAIN_LOG 指定日志文件。
  Ray 临时目录默认 /data/xiyan.zhao/work/.ray_de，使用 data 分区。
EOF
    exit 0 ;;
  --prepare-only|--check|--smoke) mode=("$1"); shift ;;
esac

if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]; then
  echo "此对齐实验使用单卡；请通过 CUDA_VISIBLE_DEVICES 指定一个物理 GPU 编号（默认 2）。" >&2
  exit 1
fi
if [[ "$ROLLOUT_N" != 4 ]]; then
  echo "Draft 的 2×2 分支要求 ROLLOUT_N=4。" >&2
  exit 1
fi

if [[ "${mode[0]-}" != --check && "${mode[0]-}" != --prepare-only ]]; then
  log_file="${DRAFT_EMOR3_TRAIN_LOG:-$project_dir/outputs/emoset_draft_grpo_emor3_aligned/logs/train_draft_emor3_aligned_$(date +%Y%m%d_%H%M%S)_$$.log}"
  mkdir -p -- "$(dirname -- "$log_file")"
  export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
  export PYTHONUNBUFFERED=1
  exec > >(tee -a -- "$log_file") 2>&1
  echo "Draft GRPO → 原版 EMO-R3 参数；物理 GPU $CUDA_VISIBLE_DEVICES。"
  echo "完整训练日志：$log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" --draft-emor3-aligned "${mode[@]}" "$@"
