#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /data/xiyan.zhao/anaconda3/etc/profile.d/conda.sh
conda activate draftout
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=2
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export MODEL_PATH="${MODEL_PATH:-/data/xiyan.zhao/work/model/Qwen3.5-2B-Draft-GRPO-step2000}"
export OUTPUT_DIR="${OUTPUT_DIR:-$project_dir/outputs/emoset_grpo/evaluation/draft_step2000}"
batch_size="${BATCH_SIZE:-128}"
extra=()
case "${1-}" in
  --dry-run) extra=(--dry-run) ;;
  --help|-h)
    echo '用法：bash scripts/run_draft_grpo_evaluation.sh [--dry-run]'
    echo 'GPU2；最终Draft GRPO模型；训练同款提示词；唯一boxed标签评分。'
    echo 'EmoSet test、Emotion6/Emo8/Abstract全集；Abstract并列取CSV首个最高票。'
    exit 0 ;;
  '') ;;
  *) echo "Unknown argument: $1" >&2; exit 1 ;;
esac
cd "$project_dir"
python -B -m emotion_eval.infer \
  --model "$MODEL_PATH" --data-root /data/xiyan.zhao/work/dataset --output-dir "$OUTPUT_DIR" \
  --datasets emoset emotion6 emo8 --backend vllm --prompt-style draft_grpo \
  --device cuda:0 --dtype bfloat16 --batch-size "$batch_size" --max-new-tokens 1024 \
  --min-pixels 65536 --max-pixels 262144 --no-do-sample \
  --presence-penalty 0 --repetition-penalty 1 --seed 42 --resume "${extra[@]}"
python -B -m emotion_eval.abstract_infer \
  --model "$MODEL_PATH" --output-dir "$OUTPUT_DIR" --batch-size "$batch_size" \
  --max-new-tokens 1024 --prompt-style draft_grpo --tie-policy first-column --resume "${extra[@]}"
if (( ${#extra[@]} )); then exit 0; fi

python -B - <<'PY'
import csv
import json
import os
from pathlib import Path

output = Path(os.environ['OUTPUT_DIR'])
references = output.parent
counts = {'emoset':17716, 'emotion6':1980, 'emo8':8930, 'abstract':280}
allowed = {'model', 'prompt', 'prompt_style', 'format_version', 'response_format'}
summary, comparison = {}, []
for dataset, count in counts.items():
    directory = output / dataset
    grpo_dir = references / ('step2000_abstract' if dataset == 'abstract' else 'step2000') / dataset
    base_dir = references / 'base_qwen35_2b_grpo_prompt' / dataset
    config = json.loads((directory/'config.json').read_text())
    previous = json.loads((grpo_dir/'config.json').read_text())
    assert config['model'] == os.environ['MODEL_PATH'] and config['prompt_style'] == 'draft_grpo'
    assert {k:v for k,v in config.items() if k not in allowed} == {
        k:v for k,v in previous.items() if k not in allowed
    }, f'Unexpected protocol change for {dataset}'
    current, grpo, base = [json.loads((d/'metrics.json').read_text()) for d in (directory,grpo_dir,base_dir)]
    assert current['num_samples'] == grpo['num_samples'] == base['num_samples'] == count
    if dataset == 'abstract':
        assert current['tie_policy'] == grpo['tie_policy'] == base['tie_policy'] == 'first-column'
    summary[dataset] = current
    row = {'dataset':dataset, 'num_samples':count}
    for name, metrics in (('draft',current),('grpo',grpo),('base',base)):
        row.update({f'{name}_{key}':metrics[key] for key in ('accuracy','macro_f1')})
    for name, metrics in (('grpo',grpo),('base',base)):
        row.update({f'draft_minus_{name}_{key}_pp':100*(current[key]-metrics[key]) for key in ('accuracy','macro_f1')})
    comparison.append(row)
temporary = output/'summary.json.tmp'
temporary.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
temporary.replace(output/'summary.json')
with (output/'results.csv').open('w',newline='') as f:
    fields=['dataset','num_samples','num_correct','accuracy','macro_f1','num_invalid']
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
    writer.writerows({key:metrics[key] for key in fields} for metrics in summary.values())
with (output/'comparison_with_grpo_base.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(comparison[0])); writer.writeheader(); writer.writerows(comparison)
print(json.dumps(comparison,ensure_ascii=False),flush=True)
PY
