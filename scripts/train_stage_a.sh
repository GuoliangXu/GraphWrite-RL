#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
  echo "Usage: bash scripts/train_stage_a.sh STAGE_A.jsonl INITIALIZER OUTPUT_DIR" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo/src:${PYTHONPATH:-}"
python "$repo/scripts/train_sft.py" --samples "$1" --model "$2" --out-dir "$3" \
  --report "$3/train_report.json" --epochs 1 --batch-size 2 --grad-accum-steps 8 \
  --lr 1e-5 --max-len 4096 --seed 42 --dtype bfloat16 --grad-ckpt \
  --lora --lora-r 64 --lora-alpha 128 --lora-dropout 0.05
