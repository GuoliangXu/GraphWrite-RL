# Training and evaluation

Run the commands below from the repository root. Paths such as `$MODEL_DIR` are directories on your machine. Set `PYTHONPATH` once:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

## Evaluate a policy

Use a local copy of the policy export, including its `lora_adapter/` folder, and the source directory produced by the data preparation script. This command evaluates one HotpotQA question. Remove the last two flags to evaluate the 600 in-domain questions.

```bash
python scripts/evaluate.py --model "$MODEL_DIR" --nested-lora-adapter-mode require \
  --data-dir "$DATA_DIR" --split-manifest data/evaluation_split_ids.json \
  --candidate-bank data/bank.merged.jsonl --candidate-manifest data/manifest.merged.json \
  --output-jsonl runs/example/rows.jsonl --summary-json runs/example/summary.json \
  --run-id example --datasets hotpotqa --limit-per-dataset 1
```

The runtime loads the parent model, applies the nested PEFT adapter, then decodes greedily. Device placement defaults to `auto`. To keep both the parent and the adapter in CPU memory throughout loading and inference, append `--device cpu`. For a single accelerator, use `--device cuda` or `--device mps`. The selected device must have enough memory to load the model and merge the adapter.

Output files contain the per-question metrics and answers. Use a new output directory on each run. The names `cograph_r1` and `v32` in the runtime are the identifiers used to train and score the checkpoints. `src/graphwrite_rl/` preserves the method snapshot from the paper's code supplement. Use the runtime through the commands here to retain the checkpoint's original prompt and action protocol.

## Ledger checks

```bash
python scripts/check_ledger.py
python scripts/run_ledger_cases.py --data-dir "$DATA_DIR" --out-prefix runs/ledger/cases
```

The first command summarizes the 42 archived stress cases. The second generates control and trap trajectories from the prepared source corpus and checks the rewards using the runtime.

## Stage A data and supervised training

```bash
python scripts/prepare_parquet.py --data-dir "$DATA_DIR" \
  --split-manifest data/evaluation_split_ids.json --out-dir runs/input \
  --prefix formal --splits formal_train test
bash scripts/build_stage_a.sh runs/input/formal_mixed_formal_train_n2400.parquet \
  "$DATA_DIR" runs/stage_a_inputs table1
bash scripts/train_stage_a.sh runs/stage_a_inputs/stage_a_mixed_source_admissible_sft.jsonl \
  "$INITIALIZER_DIR" runs/stage_a
```

The primary policy (Table 1) uses 27,506 training records. For the matched ablations (Table 2), use `table2` in the construction command to obtain 27,555. You can also decompress the corresponding published file from `data/stage_a/` and use it directly. The primary recipe restores the earlier relation verifier and prompt formatting in a temporary directory. Both generated files were checked byte for byte against the historical training hashes.

`INITIALIZER_DIR` is the action-format model used before Stage A. The trained Stage C model is sufficient for inference. Stage A emits `adapter/` as well as a merged `final/` export. For continuation training, use the original input base and its matching adapter. Applying the same adapter to a model which already includes it would count its update twice.

## Stages B and C

The reported setup used four Linux GPUs and CUDA 12.8. The key runtime versions are listed in `configs/training_settings_summary.yaml`. After installing the CUDA PyTorch 2.7.0 wheel and a compatible flash-attn build, install the GRPO dependencies in `configs/requirements-grpo.txt` in the training environment. The pinned public veRL revision has the same package version and checkpoint-merger source SHA256 as the recorded training runtime. The Linux training requirements resolve together for Python 3.12. Package resolution does not validate CUDA kernels or reproduce the original training job. A full four-GPU training run has not been repeated for this release.

```bash
export DATA_DIR TRAIN_FILE CANDIDATE_BANK CANDIDATE_MANIFEST
export TRAIN_FILE="$PWD/runs/input/formal_mixed_formal_train_n2400.parquet"
export CANDIDATE_BANK="$PWD/data/bank.merged.jsonl"
export CANDIDATE_MANIFEST="$PWD/data/manifest.merged.json"

MODEL="$INITIALIZER_DIR" MODEL_LORA_ADAPTER_PATH="$PWD/runs/stage_a/adapter" \
  bash scripts/train_grpo.sh B
python scripts/export_checkpoint.py \
  --actor-dir checkpoints/graphwrite_stage_B/global_step_200/actor \
  --target-dir checkpoints/graphwrite_stage_B/export \
  --out-manifest checkpoints/graphwrite_stage_B/export.json --expected-r 64 --expected-alpha 128

MODEL="$PWD/checkpoints/graphwrite_stage_B/export" \
  MODEL_LORA_ADAPTER_PATH="$PWD/checkpoints/graphwrite_stage_B/export/lora_adapter" \
  bash scripts/train_grpo.sh C
```

Stage B uses 200 updates with graph bonus weight 0.30. Stage C uses 600 with weight 0.10. Use the same export script with the Stage C actor and a fresh output directory to produce the final policy layout. Checkpoint export verifies the four shards and adapter. The environment in the reported experiment included the source-admissibility gate in both stages.

## Analysis

- `analysis/paired_scores.py results/table2/full_seed42.jsonl.gz results/table2/d4_seed42.jsonl.gz` computes the paired F1 difference using all matching questions and 20,000 bootstrap resamples. This standalone computation sorts question IDs and starts a fresh random stream. Its interval may differ slightly from the archived joint bootstrap over multiple contrasts.
- `score.py` validates and summarizes runtime evaluation rows. `analysis/score_answer_similarity.py` computes the optional SBERT diagnostic (requires `sentence-transformers`).
- `analysis/evaluate_control.py --base-evaluator scripts/evaluate.py` accepts the normal evaluation arguments plus `--control-mode heuristic` or `--candidate-drop-rate 0.5`. Use the Stage A SFT policy for the fixed rule and the matched Table 2 Full policy for random candidate removal. `analysis/summarize_controls.py` computes the paired comparisons.
- `analysis/build_cited_support_packets.py` and `analysis/build_visible_support_packets.py` prepare the two semantic evaluation protocols. `analysis/judge_support.py` is an opt-in evaluator that sends the specified packets to the OpenAI API using the caller's `OPENAI_API_KEY`; it may incur charges. The analysis scripts compute support rates and paired confidence intervals from saved judgments.
- `kgeir/run_kgeir.py` runs the matched external comparator against a local OpenAI-compatible service, using a separately downloaded copy of the authors' original prompts at the revision in `kgeir/UPSTREAM.json`. Place the upstream file at `scripts/kgeir/vendor/kg_enhanced_mhqa.py` as listed in that manifest. The runner checks its SHA256. `kgeir/summarize_complete_kgeir.py` computes the paired comparison and retains failures in the denominator.

Each Python command accepts `--help` for its input and output arguments.
