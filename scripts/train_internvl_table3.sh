#!/usr/bin/env bash
# Both Table 3 runs use the full 2B G=4 Draftout optimizer and rollout budget.
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
root="$project/outputs/internvl35_2b_g4"
method=${1:?Usage: train_internvl_table3.sh grpo|draftout [--check]}
run="$root/$method"
mode=()
engine=actor_rollout_ref.rollout.engine_kwargs.vllm
case "$method" in
    draftout) mode=(--draft-module2); options=("~$engine.mamba_cache_mode" "draft_grpo.opsd_alpha=0.05") ;;
    grpo) options=() ;;
    *) exit 2 ;;
esac
if [[ ${2:-} == --check ]]; then
    mode+=(--check)
elif [[ $# != 1 ]]; then
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
export MODEL_PATH="$(realpath -e -- "$project/../model/InternVL3_5-2B-Instruct-HF")"
export BATCH_SIZE=16 GRADIENT_ACCUMULATION_STEPS=2 ROLLOUT_N=4
export RAY_TMPDIR="/tmp/iv35_${UID}_$method" HF_DATASETS_CACHE="$root/cache/datasets"
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
unset RAY_ADDRESS DATA_DIR
mkdir -p "$RAY_TMPDIR" "$run"
exec bash "$project/scripts/run_emoset_grpo.sh" "${mode[@]}" "${options[@]}" \
    +internvl=true data.image_patch_size=14 "data.cache_dir=$root/cache/verl" \
    actor_rollout_ref.actor.optim.lr=2.0e-6 actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.rollout.enforce_eager=false actor_rollout_ref.rollout.enable_prefix_caching=true \
    actor_rollout_ref.rollout.enable_chunked_prefill=true ++actor_rollout_ref.rollout.limit_images=1 \
    "++$engine.compilation_config.mode=0" "++$engine.compilation_config.cudagraph_mode=FULL_DECODE_ONLY" \
    "++$engine.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,32]" \
    "++$engine.mm_processor_kwargs={crop_to_patches:false,min_patches:1,max_patches:1}" \
    "trainer.experiment_name=internvl35_2b_g4_$method" trainer.resume_mode=auto \
    "trainer.default_local_dir=$run/checkpoints" "trainer.validation_data_dir=$run/validation" \
    "trainer.rollout_data_dir=$run/rollout" trainer.max_actor_ckpt_to_keep=1 \
    +ray_kwargs.ray_init.address=local ray_kwargs.ray_init.num_cpus=16 ++ray_kwargs.ray_init.include_dashboard=false
