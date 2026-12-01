#!/usr/bin/env bash
# Convert training questions into the three Stage A action trajectories.
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: bash scripts/build_stage_a.sh TRAIN.parquet DATA_DIR OUTPUT_DIR [table1|table2]" >&2
  exit 2
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$repo/src:${PYTHONPATH:-}"
# The earlier main-policy dataset used a different relation vocabulary and prompt formatter.
# Apply just those historical data-generation routines in a temporary import directory.
case "${4:-table2}" in
  table1)
    restored=$(mktemp -d)
    trap 'rm -rf -- "$restored"' EXIT
    cp -R "$repo/src/cograph_r1" "$restored/"
    (cd "$restored" && patch -s -p0 < "$repo/configs/stage_a_primary.patch")
    export PYTHONPATH="$restored:$PYTHONPATH"
    ;;
  table2) ;;
  *) echo "Select table1 or table2." >&2; exit 2 ;;
esac
train_file=$1
data_dir=$2
out=$3
mkdir -p "$out"
for plan in sequential_supports repair_bridge no_write_recovery; do
  python "$repo/scripts/build_action_records.py" --parquet "$train_file" --data-dir "$data_dir" \
    --out "$out/$plan.jsonl" --report "$out/$plan.report.json" --plan "$plan" \
    --completion-style bare --prompt-style agent_loop_turn --max-supports-per-row 2 --t-max 12
done
cat "$out/sequential_supports.jsonl" "$out/repair_bridge.jsonl" "$out/no_write_recovery.jsonl" \
  > "$out/stage_a_mixed_source_admissible_sft.jsonl"
wc -l "$out/"*.jsonl
