#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$project_dir/outputs/emoset_grpo_emor3_aligned/cache/datasets}"
# Ray appends /ray/session_<timestamp>_<pid>/sockets/plasma_store.
# Linux AF_UNIX paths must fit in 107 bytes, including that suffix.
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/grpo_emor3_${UID}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=1

mode=()
case "${1-}" in
  --help|-h)
    cat <<'EOF'
用法：bash scripts/run_emoset_grpo_emor3_aligned.sh [--prepare-only|--check|--smoke] [Hydra overrides...]
  普通 GRPO 使用原版 EMO-R3 的训练参数，保留 GRPO_PROMPT 和 0/1 正确性奖励。
  默认物理 GPU 4、原版 Qwen3.5-2B；8,000 张训练图、256 张验证图。
  微批 16 回答 × 梯度累积 2、每图 4 条回答；每步 8 图，共 2 epochs / 2,000 steps。
  lr=2e-6、weight_decay=0.01、KL loss=0.01、PPO clip=0.2/0.3、dual clip=3。
  token-mean loss、fused AdamW、FSDP1，参数/归约/buffer 均为 BF16。
  开启 FULL_DECODE_ONLY CUDA Graph；vLLM 显存比例 0.35、上下文上限 3,072。
  每 25 步验证/保存；验证也按原版 EMO-R3 采样：temperature=0.6、top_p=0.95、n=1、batch=64。
  old log-prob 使用独立 actor 前向，与原版 EMO-R3 对齐；保留 async rollout，不生成反思。
  默认从原模型开始；已有 checkpoint 时拒绝覆盖，续跑请追加 trainer.resume_mode=auto。
  独立输出：outputs/emoset_grpo_emor3_aligned/{checkpoints,logs,cache}。
  --check：仅 CPU 预检配置、数据和处理器，不加载权重。
  --prepare-only：准备普通 GRPO 数据；--smoke：独立目录执行 1 个训练 step，需要 GPU。
  支持 CUDA_VISIBLE_DEVICES(单卡)、BATCH_SIZE、GRADIENT_ACCUMULATION_STEPS、ROLLOUT_N、MODEL_PATH、PYTHON_BIN。
  可用 GRPO_EMOR3_TRAIN_LOG 指定日志文件；默认日志名带时间及 PID。
EOF
    exit 0 ;;
  --prepare-only|--check|--smoke) mode=("$1"); shift ;;
esac

if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-7]$ ]]; then
  echo "此对齐实验使用单卡；请通过 CUDA_VISIBLE_DEVICES 指定一个物理 GPU 编号（默认 4）。" >&2
  exit 1
fi

if [[ "${mode[0]-}" != --check && "${mode[0]-}" != --prepare-only ]]; then
  log_file="${GRPO_EMOR3_TRAIN_LOG:-$project_dir/outputs/emoset_grpo_emor3_aligned/logs/train_grpo_emor3_aligned_$(date +%Y%m%d_%H%M%S)_$$.log}"
  mkdir -p -- "$(dirname -- "$log_file")"
  export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
  export PYTHONUNBUFFERED=1
  exec > >(tee -a -- "$log_file") 2>&1
  echo "普通 GRPO → 原版 EMO-R3 参数；物理 GPU $CUDA_VISIBLE_DEVICES。"
  echo "完整训练日志：$log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" --emor3-aligned "${mode[@]}" "$@"
