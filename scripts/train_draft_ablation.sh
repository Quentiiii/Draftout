#!/usr/bin/env bash
# Match the Qwen3.5-2B G=4 module2 run. One experiment per visible GPU.
set -euo pipefail
if (( $# < 4 || $# > 5 )) || [[ ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 VARIANT GPU RUN_DIR SCRATCH_DIR [--check]" >&2
    exit 2
fi
variant=$1
gpu=$2
run=$(realpath -m -- "$3")
scratch=$(realpath -m -- "$4")
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
mode=sae
drafts=2
shrink=1.0
alpha=0.0
normalize=false
case "$variant" in
    flat) mode=grpo; normalize=true; drafts=4 ;;
    tree) mode=grpo; normalize=true ;;
    sae) ;;
    sae_vs) shrink=0.1 ;;
    sae_sd) alpha=0.05 ;;
    *) echo "Unknown ablation $variant" >&2; exit 2 ;;
esac
check=()
if (( $# == 5 )); then
    [[ "$5" == --check ]] || exit 2
    check=(--check)
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export MODEL_PATH="$project/../model/Qwen3.5-2B"
export MODEL_PATH="$(realpath -e -- "$MODEL_PATH")"
export DATA_DIR="$project/outputs/emoset_grpo/data_draft_8k_seed42"
export BATCH_SIZE=16 GRADIENT_ACCUMULATION_STEPS=2 ROLLOUT_N=4
export RAY_TMPDIR="$scratch/r" HF_DATASETS_CACHE="$scratch/cache/datasets"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
unset RAY_ADDRESS
mkdir -p "$RAY_TMPDIR" "$run" "$scratch/ckpt"
exec bash "$project/scripts/run_emoset_grpo.sh" --draft-module2 "${check[@]}" \
    actor_rollout_ref.actor.optim.lr=2.0e-6 actor_rollout_ref.actor.loss_agg_mode=token-mean \
    "+draft_grpo.advantage_mode=$mode" "algorithm.norm_adv_by_std_in_grpo=$normalize" \
    "draft_grpo.num_drafts=$drafts" "draft_grpo.num_continuations_per_draft=$((4 / drafts))" \
    "draft_grpo.shrink_min=$shrink" "draft_grpo.opsd_alpha=$alpha" \
    "trainer.experiment_name=draft_2b_g4_$variant" trainer.resume_mode=auto \
    "trainer.default_local_dir=$scratch/ckpt" "trainer.validation_data_dir=$run/validation" \
    "trainer.rollout_data_dir=$run/rollout" trainer.max_actor_ckpt_to_keep=1 \
    +ray_kwargs.ray_init.address=local ray_kwargs.ray_init.num_cpus=16 \
    ++ray_kwargs.ray_init.include_dashboard=false "data.cache_dir=$scratch/cache/verl"
