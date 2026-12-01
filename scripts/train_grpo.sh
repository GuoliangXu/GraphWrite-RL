#!/usr/bin/env bash
# Launch Stage B or C on the four-GPU formal configuration.
set -euo pipefail
stage=${1:-}
shift || true
case "$stage" in
  B) export TOTAL_TRAINING_STEPS=200 SAVE_FREQ=200 REWARD_STAGE=stage_b_graph_text_control
     export LAMBDA_B_GRAPH=${LAMBDA_B_GRAPH:-0.30} ;;
  C) export TOTAL_TRAINING_STEPS=600 SAVE_FREQ=600 REWARD_STAGE=stage_c_hard_gated_qa
     export LAMBDA_B_GRAPH=${LAMBDA_B_GRAPH:-0.10} ;;
  *) echo "Usage: bash scripts/train_grpo.sh B|C [veRL overrides...]" >&2; exit 2 ;;
esac
: "${MODEL:?Set the base checkpoint directory for the input stage}"
: "${MODEL_LORA_ADAPTER_PATH:?Set the matching LoRA adapter path for this base}"
: "${TRAIN_FILE:?Set the path to the formal training parquet}"
: "${DATA_DIR:?Set the source corpus directory}"
: "${CANDIDATE_BANK:?Set the frozen candidate-bank JSONL}"
: "${CANDIDATE_MANIFEST:?Set the candidate-bank manifest JSON}"
export VAL_FILE=${VAL_FILE:-$TRAIN_FILE}
export EXP_NAME=${EXP_NAME:-graphwrite_stage_$stage}
export PROJECT_NAME=GraphWrite-RL OUT_DIR=${OUT_DIR:-checkpoints/$EXP_NAME}
export TRACE_DIR=${TRACE_DIR:-results/$EXP_NAME/traces} ROLLOUT_DIR=${ROLLOUT_DIR:-results/$EXP_NAME/rollouts}
export N_GPUS=4 FSDP_SIZE=4 AGENT_NUM_WORKERS=4 ROLLOUT_TP_SIZE=1
export TRAIN_BATCH_SIZE=4 VAL_BATCH_SIZE=12 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=4
export PPO_MICRO_BATCH_SIZE_PER_GPU=1 TOTAL_EPOCHS=1 TEST_FREQ=-1
export ACTOR_USE_KL_LOSS=true ACTOR_KL_LOSS_COEF=0.001 ACTOR_KL_LOSS_TYPE=low_var_kl
export DATA_SHUFFLE=true ACTOR_SHUFFLE=true LR=5e-6
export LORA_R=64 LORA_ALPHA=128 REQUIRE_MODEL_LORA_ADAPTER=1
export MAX_RESPONSE_LENGTH=8192 MAX_MODEL_LEN=12288 MAX_NUM_BATCHED_TOKENS=12288
export PPO_MAX_TOKEN_LEN_PER_GPU=16384 MAX_NUM_SEQS=8 UPDATE_WEIGHTS_BUCKET_MB=1024
export VLLM_USE_V1=1 NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-1}
export HARD_GATE_TERMINAL_REWARD=1 REQUIRE_CLOSED_CHAIN_GRAPH_REWARD=1
export T_MAX=12 SOURCE_K=5 GRAPH_K=10 Q_SRC_EPSILON=0.05 ALPHA_COST=0.05 BETA_VIOLATION=0.20
export METHOD=v4_sa_curriculum_r64 ABLATION=${ABLATION:-ours_full} EVAL_SPLIT=formal_train
export SEED=${SEED:-42} PYTHONHASHSEED=${SEED:-42}
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_verl.sh" "$@"
