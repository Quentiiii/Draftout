#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
launcher=run_emoset_grpo_4b_emor3_aligned
output_name=emoset_grpo_4b_emor3_aligned
experiment=emoset_grpo_4b_8k_bs8_emor3_aligned_2gpu
ray_tmpdir="/tmp/grpo4b_${UID}"
recipe=--emor3-aligned
parameter_description='EMO-R3 对齐版参数'
prompt_style=grpo
method='普通 GRPO'
smoke_steps=1
recipe_overrides=()
if [[ "${1-}" == --draft || "${1-}" == --draft-original-grpo ]]; then
  draft_recipe="$1"
  shift
  launcher=run_emoset_draft_grpo_4b_emor3_aligned
  output_name=emoset_draft_grpo_4b_emor3_aligned
  experiment=emoset_draft_grpo_4b_8k_bs8_emor3_aligned_2gpu
  ray_tmpdir="${project_dir%/*}/.ray_d4"
  recipe=--draft-emor3-aligned
  prompt_style=draft
  method='Draft GRPO'
  smoke_steps=21
  if [[ "$draft_recipe" == --draft-original-grpo ]]; then
    launcher=run_emoset_draft_grpo_4b
    output_name=emoset_draft_grpo_4b_original_grpo
    experiment=emoset_draft_grpo_4b_8k_bs8_original_grpo_2gpu
    ray_tmpdir="${project_dir%/*}/.ray_dg"
    recipe=--draft
    parameter_description='原普通 GRPO 参数，沿用微批内 token 平均和微批间等权'
    recipe_overrides=(
      actor_rollout_ref.actor.loss_agg_mode=token-mean
      +ray_kwargs.ray_init.address=local
    )
    if [[ "${1-}" == --lr-2e-6 || "${1-}" == --module2 ]]; then
      if [[ "$1" == --lr-2e-6 ]]; then shift; fi
      output_name+=_lr2e6
      experiment+=_lr2e6
      ray_tmpdir="${project_dir%/*}/.ray_dg2"
      parameter_description+='，actor 学习率为 2e-6'
      recipe_overrides+=(actor_rollout_ref.actor.optim.lr=2.0e-6)
      if [[ "${1-}" == --module2 ]]; then
        shift
        recipe=--draft-module2
        opsd_alpha="${OPSD_ALPHA:-0.05}"
        if [[ ! "$opsd_alpha" =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
          echo "OPSD_ALPHA 需要非负数，例如 0.05 或 0。" >&2
          exit 2
        fi
        output_name+="_module2_alpha${opsd_alpha}"
        experiment+="_module2_alpha${opsd_alpha}"
        ray_tmpdir="${project_dir%/*}/.ray_dm2"
        parameter_description+="，shrink_min=0.1，模块二 opsd_alpha=$opsd_alpha"
        recipe_overrides+=("draft_grpo.opsd_alpha=$opsd_alpha")
      elif [[ "${1-}" == --shrink-min-0.2 ]]; then
        shift
        output_name+=_shrink02
        experiment+=_shrink02
        ray_tmpdir="${project_dir%/*}/.ray_ds2"
        parameter_description+='，Draft 收缩系数下限为 0.2'
        recipe_overrides+=(draft_grpo.shrink_min=0.2)
      fi
    fi
  fi
elif [[ "${1-}" == --2b-loss-weighting ]]; then
  shift
  launcher+=_2b_loss_weighting
  output_name+=_2b_loss_weighting
  experiment+=_2b_loss_weighting
  ray_tmpdir="/tmp/grpo4bw_${UID}"
  recipe_overrides=(actor_rollout_ref.actor.align_dp_microbatch_token_mean=true)
fi
output_dir="$project_dir/outputs/$output_name"
mode=${1:-train}
if (( $# > 1 )); then
  echo "只接受一个模式参数，使用 --help 查看用法。" >&2
  exit 2
fi
case "$mode" in
  -h|--help)
    cat <<EOF
用法：bash scripts/$launcher.sh [--check|--smoke|--resume]
默认启动 Qwen3.5-4B 的 ${method} 训练，使用${parameter_description}。
默认 GPU 2,3。可用 CUDA_VISIBLE_DEVICES=6,7 选择另一对物理卡。
每卡 micro-batch 8 条回答 × 2 卡 × 累积 2 次 = 每步 32 条回答（8 图 × 4）。
--check 仅在 CPU 检查配置、数据、奖励和 4B 处理器。
--smoke 在独立目录执行 ${smoke_steps} 个双卡训练步；--resume 从本实验最新 checkpoint 续训。
训练产物位于 outputs/$output_name/。
EOF
    if [[ "$launcher" == *_2b_loss_weighting ]]; then
      echo "按 2B 单卡的顺序每 16 条回答分组，每卡处理一组，并按组内有效回答 token 数加权。"
    fi
    if [[ "$launcher" == run_emoset_draft_grpo_4b ]]; then
      echo "学习率与收缩下限对照实验：bash scripts/$launcher.sh --lr-2e-6 [--shrink-min-0.2] [--check|--smoke|--resume]"
      echo "模块二：bash scripts/$launcher.sh --module2 [--check|--smoke|--resume]，使用 lr=2e-6、shrink_min=0.1。"
      echo "OPSD_ALPHA 默认 0.05。OPSD_ALPHA=0 恢复模块一的 advantage，不同取值的训练产物单独保存。"
    fi
    if [[ "$prompt_style" == draft ]]; then
      echo "前 20 步预热，随后每图 2 个 draft × 2 条续写；训练使用分段 advantage 和 EMA 收缩。"
      echo "每个微批内按有效回答 token 平均，整步 4 个微批各占 25%。"
    fi
    exit 0 ;;
  train|--check|--smoke|--resume) ;;
  *) echo "未知模式 $mode，请使用 --help 查看用法。" >&2; exit 2 ;;
esac

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^([0-7]),([0-7])$ ]] || [[ "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
  echo "CUDA_VISIBLE_DEVICES 需要两个不同的 GPU 编号，例如 2,3。" >&2
  exit 2
fi

# The shared launcher derives the global image batch and per-rank actor/log-prob batches.
export MODEL_PATH="${project_dir%/*}/model/Qwen3.5-4B"
export BATCH_SIZE=8 GRADIENT_ACCUMULATION_STEPS=2 ROLLOUT_N=4
export DATA_DIR="$output_dir/data_${prompt_style}_8k_seed42"
export HF_DATASETS_CACHE="$output_dir/cache/datasets"
export RAY_TMPDIR="$ray_tmpdir"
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
  echo "未找到此 4B 实验的 checkpoint 指针：$checkpoint_dir" >&2
  exit 1
fi
if [[ "$mode" != --check ]]; then
  mkdir -p "$output_dir/logs"
  log_file="$output_dir/logs/${experiment}_$(date +%Y%m%d_%H%M%S)_$$.log"
  export PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1
  exec > >(tee -a -- "$log_file") 2>&1
  echo "Qwen3.5-4B | GPU $CUDA_VISIBLE_DEVICES | $log_file"
fi

exec bash "$project_dir/scripts/run_emoset_grpo.sh" "$recipe" "${options[@]}" \
  "${recipe_overrides[@]}" \
  "trainer.experiment_name=$experiment" \
  "trainer.default_local_dir=$checkpoint_dir" \
  "trainer.resume_mode=$resume_mode" \
  "ray_kwargs.ray_init.num_cpus=16" \
  "data.cache_dir=$output_dir/cache/verl"
