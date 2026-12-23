#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export BATCH_SIZE="${BATCH_SIZE:-16}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
mode=()
case "${1-}" in
  --help|-h)
    cat <<'EOF'
用法：bash scripts/run_emoset_draft_grpo.sh [--prepare-only|--check|--smoke] [Hydra overrides...]
  复用 run_emoset_grpo.sh 的模型、样本 ID 和 PPO 配置。
  使用 EMOTION_ANALYSIS_DRAFT_PROMPT；数据独立保存在 data_draft_8k_seed42。
  固定只用物理 GPU 2，单卡 batch 16、梯度累积 2；每步 8 图 / 32 条完整回答。
  固定 8,000 张训练图，训练 2 epochs，共 2,000 步（含预热）。
  可通过 BATCH_SIZE 和 GRADIENT_ACCUMULATION_STEPS 覆盖默认值。
  从头训练先做 20 步普通 GRPO；恢复 checkpoint 时直接继续 Draft GRPO，不重新预热。
  Draft 阶段每图采样 2 draft × 2 continuation。
  开启 decode CUDA Graph；每个 draft 完成即并发提交其两条续写。
  同图请求共享服务器亲和性，开启 Qwen3.5 align 前缀缓存。
  本环境缓存块约 544 tokens；更短的共享前缀不保证命中，实际命中数写入 rollout。
  Draft GRPO 阶段使用 batch 全局收缩系数与分段 advantage，不做 group normalization。
  无有效 draft 时将整条输出作为后缀训练，并记录 fallback 次数。
  独立实验：outputs/emoset_grpo/checkpoints/emoset_draft_grpo_2b_8k_warmup20_fallback_graph_apc。
  --check：仅 CPU 预检，不加载模型权重。
  --smoke：独立目录中运行 21 步（20 步 warmup + 1 步 Draft GRPO），需要 GPU。
  训练输出与分支 ID：实验目录下 rollout/<step>.jsonl。
  完整终端日志：outputs/emoset_grpo/logs/train_draft_日期时间_PID.log。
  可用 DRAFT_TRAIN_LOG 指定日志文件；默认启用 HYDRA_FULL_ERROR=1。
  参数：draft_grpo.ema_beta=0.9 draft_grpo.shrink_min=0.1 draft_grpo.eps=1e-6。
  总轮数表示累计轮数；默认 draft_grpo.warmup_on_resume=false。
EOF
    exit 0 ;;
  --prepare-only|--check|--smoke) mode=("$1"); shift ;;
esac

if [[ "${mode[0]-}" != --check && "${mode[0]-}" != --prepare-only ]]; then
  log_file="${DRAFT_TRAIN_LOG:-$project_dir/outputs/emoset_grpo/logs/train_draft_$(date +%Y%m%d_%H%M%S)_$$.log}"
  mkdir -p -- "$(dirname -- "$log_file")"
  export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
  export PYTHONUNBUFFERED=1
  exec > >(tee -a -- "$log_file") 2>&1
  echo "完整训练日志：$log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" --draft "${mode[@]}" "$@"
