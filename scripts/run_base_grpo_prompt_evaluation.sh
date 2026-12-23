#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=3
export OUTPUT_DIR="$project_dir/outputs/emoset_grpo/evaluation/base_qwen35_2b_grpo_prompt"
export MODEL_PATH="$OUTPUT_DIR/model_view"
export BATCH_SIZE=128
cd "$project_dir"

# model_view links original base weights and uses the GRPO stopping configuration.
# Reuse the trained-model evaluation settings, changing only model and output.
bash scripts/run_grpo_evaluation.sh
bash scripts/run_abstract_grpo_evaluation.sh \
  --model "$MODEL_PATH" --output-dir "$OUTPUT_DIR" \
  --batch-size 128 --max-new-tokens 1024 --tie-policy first-column

/data/xiyan.zhao/anaconda3/envs/draftout/bin/python -B - <<'PY'
import csv
import json
import os
from pathlib import Path

output = Path(os.environ['OUTPUT_DIR'])
references = output.parent
counts = {'emoset':17716, 'emotion6':1980, 'emo8':8930, 'abstract':280}
summary, comparison = {}, []
for dataset, count in counts.items():
    current_dir = output / dataset
    reference_dir = references / ('step2000_abstract' if dataset == 'abstract' else 'step2000') / dataset
    config = json.loads((current_dir/'config.json').read_text())
    trained_config = json.loads((reference_dir/'config.json').read_text())
    assert config.pop('model') == os.environ['MODEL_PATH']
    trained_config.pop('model')
    assert config == trained_config, f'Evaluation protocol differs for {dataset}'
    metrics = json.loads((current_dir/'metrics.json').read_text())
    trained = json.loads((reference_dir/'metrics.json').read_text())
    assert metrics['num_samples'] == trained['num_samples'] == count
    if dataset == 'abstract':
        assert metrics['tie_policy'] == trained['tie_policy'] == 'first-column'
    summary[dataset] = metrics
    comparison.append({
        'dataset':dataset, 'num_samples':count,
        'base_accuracy':metrics['accuracy'], 'base_macro_f1':metrics['macro_f1'],
        'grpo_accuracy':trained['accuracy'], 'grpo_macro_f1':trained['macro_f1'],
        'grpo_minus_base_accuracy_pp':100*(trained['accuracy']-metrics['accuracy']),
        'grpo_minus_base_macro_f1_pp':100*(trained['macro_f1']-metrics['macro_f1']),
    })
temporary = output/'summary.json.tmp'
temporary.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
temporary.replace(output/'summary.json')
with (output/'comparison_with_grpo.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(comparison[0]))
    writer.writeheader(); writer.writerows(comparison)
with (output/'results.csv').open('w',newline='') as f:
    fields=['dataset','num_samples','num_correct','accuracy','macro_f1','num_invalid']
    writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
    writer.writerows({key:metrics[key] for key in fields} for metrics in summary.values())
print(json.dumps(comparison,ensure_ascii=False),flush=True)
PY
