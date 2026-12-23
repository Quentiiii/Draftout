#!/usr/bin/env bash
# Launch once in tmux. Calling the same script again resumes the latest saved
# training step or starts from the remaining greedy test examples.
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
root="$project/outputs/internvl35_2b_g4"
base="$project/../model/InternVL3_5-2B-Instruct-HF"
mkdir -p "$root"/{draftout,grpo}
exec 9>>"$root/gpu7.lock"
flock -n 9 || exit 1
exec >>"$root/gpu7.log" 2>&1
source /data/xiyan.zhao/anaconda3/etc/profile.d/conda.sh
conda activate draftout
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
stage=setup
update_table3_status() {
    printf '%s %s\n' "$(date -Is)" "$1"
    printf '%s %s\n' "$(date -Is)" "$1" > "$root/status.tmp"
    mv "$root/status.tmp" "$root/status.txt"
}
trap 'rc=$?; if ((rc != 0)); then update_table3_status "failed $stage exit=$rc"; fi' EXIT
update_table3_status setup
test -s "$base/model.safetensors" && test -s "$base/conversion.json" || exit 2
nvidia-smi -i 7 --query-gpu=index,uuid,name,memory.free --format=csv
if (( $(nvidia-smi -i 7 --query-gpu=memory.free --format=csv,noheader,nounits) < 75000 )); then
    echo "GPU 7 in use, exiting."
    exit 3
fi
for method in draftout grpo; do
    run="$root/$method"
    step="$run/checkpoints/latest_checkpointed_iteration.txt"
    if [[ ! -s "$step" || "$(cat "$step")" != 2000 ]]; then
        stage="train $method"
        update_table3_status "$stage"
        bash scripts/train_internvl_table3.sh "$method" >>"$run/train.log" 2>&1
    fi
    [[ "$(cat "$step")" == 2000 ]]
    test -s "$run/checkpoints/global_step_2000/actor/model_world_size_1_rank_0.pt"
done
for method in draftout grpo; do
    run="$root/$method"
    stage="merge $method"
    update_table3_status "$stage"
    CUDA_VISIBLE_DEVICES="" python -B scripts/eval_internvl_table3.py "$method" --merge >>"$run/merge.log" 2>&1
    stage="evaluate $method"
    update_table3_status "$stage"
    python -B scripts/eval_internvl_table3.py "$method" >>"$run/eval.log" 2>&1
done
stage=summary
update_table3_status "$stage"
python -B scripts/summarize_internvl_table3.py "$root"
update_table3_status complete
