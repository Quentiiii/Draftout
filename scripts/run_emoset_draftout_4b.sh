#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3,4

case "${1-}" in
  -h|--help)
    cat <<'EOF'
用法：bash scripts/run_emoset_draftout_4b.sh [--check|--smoke|--resume]
Qwen3.5-4B Draftout，使用物理 GPU 3、4。默认学习率 2e-6，shrink_min=0.1，OPSD_ALPHA=0.05。
每卡微批 8 条回答，累积 2 次。每步共 8 张图、32 条回答。
--check 仅运行 CPU 预检；--smoke 在独立目录运行 21 步；--resume 从同一实验的最新 checkpoint 续训。
EOF
    exit 0 ;;
esac

exec bash "$script_dir/run_emoset_draft_grpo_4b.sh" --module2 "$@"
