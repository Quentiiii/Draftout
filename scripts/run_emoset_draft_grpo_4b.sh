#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_emoset_grpo_4b_emor3_aligned.sh" --draft-original-grpo "$@"
