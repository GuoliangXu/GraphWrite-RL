#!/usr/bin/env bash
set -euo pipefail

# Run a stage with veRL and the original agent-loop configuration.
REPO_ROOT=${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export VLLM_USE_V1=${VLLM_USE_V1:-1}
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
if [[ "${VLLM_USE_V1}" == "1" || "${VLLM_USE_V1}" == "true" || "${VLLM_USE_V1}" == "True" ]]; then
  # vLLM 0.9.1 V1 rejects the XFORMERS backend. Clear stale shell state by
  # default; callers must explicitly allow a known-compatible V1 backend.
  if [[ -n "${VLLM_ATTENTION_BACKEND:-}" ]]; then
    if [[ "${ALLOW_VLLM_V1_ATTENTION_BACKEND:-0}" == "1" ]]; then
      if [[ "${VLLM_ATTENTION_BACKEND}" == "XFORMERS" ]]; then
        echo "VLLM_USE_V1=1 is incompatible with VLLM_ATTENTION_BACKEND=XFORMERS." >&2
        exit 2
      fi
      export VLLM_ATTENTION_BACKEND
    else
      echo "Unsetting stale VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND} for VLLM_USE_V1=1." >&2
      unset VLLM_ATTENTION_BACKEND
    fi
  fi
else
  export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
fi

MODEL=${MODEL:?Set MODEL to the local policy directory}
TRAIN_FILE=${TRAIN_FILE:-}
if [[ -z "${TRAIN_FILE}" ]]; then
  echo "Set TRAIN_FILE explicitly; refusing to fall back to stale smoke parquets." >&2
  exit 2
fi
VAL_FILE=${VAL_FILE:-${TRAIN_FILE}}
DATA_DIR=${DATA_DIR:-data_v32_open_retrieval_graphrag_r1_labeled}
EXP_NAME=${EXP_NAME:-v32_lora_grpo_smoke}
PROJECT_NAME=${PROJECT_NAME:-cograph_v32}
OUT_DIR=${OUT_DIR:-checkpoints/rl_smoke/${EXP_NAME}}
ROLLOUT_DIR=${ROLLOUT_DIR:-results/path_b/${EXP_NAME}_rollouts}
TRACE_DIR=${TRACE_DIR:-}
RUN_ID=${RUN_ID:-${EXP_NAME}}
ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-${ROLLOUT_GPU_MEM_UTIL:-0.35}}
ENABLE_SLEEP_MODE=${ENABLE_SLEEP_MODE:-${ROLLOUT_ENABLE_SLEEP_MODE:-true}}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1536}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-6144}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}
REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-${PPO_MAX_TOKEN_LEN_PER_GPU}}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-1}
ROLLOUT_N=${ROLLOUT_N:-4}
VAL_ROLLOUT_N=${VAL_ROLLOUT_N:-1}
VAL_TEMPERATURE=${VAL_TEMPERATURE:-0.0}
VAL_TOP_P=${VAL_TOP_P:-1.0}
VAL_TOP_K=${VAL_TOP_K:--1}
VAL_DO_SAMPLE=${VAL_DO_SAMPLE:-false}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
RESUME_MODE=${RESUME_MODE:-disable}
# Smoke/ultra runs should not write final FSDP checkpoints. In verl PPO,
# any positive save_freq also saves on the last step, which can write ~31G and
# trigger FSDP clone OOM warnings for a one-step diagnostic run.
SAVE_FREQ=${SAVE_FREQ:--1}
TEST_FREQ=${TEST_FREQ:--1}
LR=${LR:-5e-6}
LORA_R=${LORA_R:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
MODEL_LORA_ADAPTER_PATH=${MODEL_LORA_ADAPTER_PATH:-}
AUTO_MODEL_LORA_ADAPTER=${AUTO_MODEL_LORA_ADAPTER:-1}
REQUIRE_MODEL_LORA_ADAPTER=${REQUIRE_MODEL_LORA_ADAPTER:-0}
export SEED=${SEED:-42}
export DATA_SEED=${DATA_SEED:-${SEED}}
export ACTOR_DATA_LOADER_SEED=${ACTOR_DATA_LOADER_SEED:-${SEED}}
export ACTOR_FSDP_SEED=${ACTOR_FSDP_SEED:-${SEED}}
export REF_FSDP_SEED=${REF_FSDP_SEED:-${SEED}}
export ROLLOUT_SEED=${ROLLOUT_SEED:-${SEED}}
export CPU_THREADS_PER_PROCESS=${CPU_THREADS_PER_PROCESS:-1}
if ! [[ "${CPU_THREADS_PER_PROCESS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CPU_THREADS_PER_PROCESS must be a positive integer, got ${CPU_THREADS_PER_PROCESS}." >&2
  exit 2
fi
export OMP_NUM_THREADS=${CPU_THREADS_PER_PROCESS}
export MKL_NUM_THREADS=${CPU_THREADS_PER_PROCESS}
export OPENBLAS_NUM_THREADS=${CPU_THREADS_PER_PROCESS}
export NUMEXPR_NUM_THREADS=${CPU_THREADS_PER_PROCESS}
UPDATE_WEIGHTS_BUCKET_MB=${UPDATE_WEIGHTS_BUCKET_MB:-192}
T_MAX=${T_MAX:-12}
STEP_MAX_TOKENS=${STEP_MAX_TOKENS:-160}
SOURCE_K=${SOURCE_K:-5}
GRAPH_K=${GRAPH_K:-10}
N_GPUS=${N_GPUS:-1}
FSDP_SIZE=${FSDP_SIZE:-${N_GPUS}}
ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE:-${ROLLOUT_TP:-1}}
AGENT_NUM_WORKERS=${AGENT_NUM_WORKERS:-${N_GPUS}}
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-true}
ACTOR_USE_DYNAMIC_BSZ=${ACTOR_USE_DYNAMIC_BSZ:-true}
ROLLOUT_LOG_PROB_USE_DYNAMIC_BSZ=${ROLLOUT_LOG_PROB_USE_DYNAMIC_BSZ:-true}
REF_LOG_PROB_USE_DYNAMIC_BSZ=${REF_LOG_PROB_USE_DYNAMIC_BSZ:-true}
BALANCE_BATCH=${BALANCE_BATCH:-true}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-1}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
DATA_SHUFFLE=${DATA_SHUFFLE:-false}
ACTOR_SHUFFLE=${ACTOR_SHUFFLE:-false}
FILTER_OVERLONG_PROMPTS=${FILTER_OVERLONG_PROMPTS:-false}
ACTOR_USE_KL_LOSS=${ACTOR_USE_KL_LOSS:-false}
ACTOR_KL_LOSS_COEF=${ACTOR_KL_LOSS_COEF:-0.001}
ACTOR_KL_LOSS_TYPE=${ACTOR_KL_LOSS_TYPE:-low_var_kl}
ACTOR_PARAM_OFFLOAD=${ACTOR_PARAM_OFFLOAD:-false}
ACTOR_GRAD_OFFLOAD=${ACTOR_GRAD_OFFLOAD:-false}
ACTOR_OPTIMIZER_OFFLOAD=${ACTOR_OPTIMIZER_OFFLOAD:-false}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-true}
ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION:-}
METHOD=${METHOD:-v4_rl}
ABLATION=${ABLATION:-ours_full}
EVAL_SPLIT=${EVAL_SPLIT:-train}
KG_SETTING=${KG_SETTING:-complete}
RETRIEVER_CONFIG_HASH=${RETRIEVER_CONFIG_HASH:-}
TEXT_RETRIEVER_CONFIG_HASH=${TEXT_RETRIEVER_CONFIG_HASH:-${RETRIEVER_CONFIG_HASH}}
GRAPH_RETRIEVER_CONFIG_HASH=${GRAPH_RETRIEVER_CONFIG_HASH:-episode_kg_default}
PROMPT_FORMATTER_HASH=${PROMPT_FORMATTER_HASH:-v32_system_prompt_3_actionmask}
SCORER_VERSION=${SCORER_VERSION:-cograph_v32_source_admissible_counter_f1_v2}
CANDIDATE_BANK=${CANDIDATE_BANK:-}
CANDIDATE_MANIFEST=${CANDIDATE_MANIFEST:-}
LAMBDA_B_GRAPH=${LAMBDA_B_GRAPH:-0.30}
GRAPH_POTENTIAL_GAMMA=${GRAPH_POTENTIAL_GAMMA:-1.0}
ALPHA_COST=${ALPHA_COST:-0.05}
BETA_VIOLATION=${BETA_VIOLATION:-0.20}
Q_SRC_EPSILON=${Q_SRC_EPSILON:-0.05}
REWARD_STAGE=${REWARD_STAGE:-source_admissible_qa}
HARD_GATE_TERMINAL_REWARD=${HARD_GATE_TERMINAL_REWARD:-0}
REQUIRE_CLOSED_CHAIN_GRAPH_REWARD=${REQUIRE_CLOSED_CHAIN_GRAPH_REWARD:-0}
MAX_ACTOR_CKPT_TO_KEEP=${MAX_ACTOR_CKPT_TO_KEEP:-1}
MAX_CRITIC_CKPT_TO_KEEP=${MAX_CRITIC_CKPT_TO_KEEP:-0}

if [[ -z "${MODEL_LORA_ADAPTER_PATH}" && "${AUTO_MODEL_LORA_ADAPTER}" == "1" && -f "${MODEL}/lora_adapter/adapter_config.json" ]]; then
  MODEL_LORA_ADAPTER_PATH="${MODEL}/lora_adapter"
fi
if [[ -n "${MODEL_LORA_ADAPTER_PATH}" && ! -f "${MODEL_LORA_ADAPTER_PATH}/adapter_config.json" ]]; then
  echo "MODEL_LORA_ADAPTER_PATH does not contain adapter_config.json: ${MODEL_LORA_ADAPTER_PATH}" >&2
  exit 2
fi
if [[ "${REQUIRE_MODEL_LORA_ADAPTER}" == "1" && -z "${MODEL_LORA_ADAPTER_PATH}" ]]; then
  echo "REQUIRE_MODEL_LORA_ADAPTER=1 but no model LoRA adapter was found or provided for MODEL=${MODEL}" >&2
  echo "Expected ${MODEL}/lora_adapter/adapter_config.json or set MODEL_LORA_ADAPTER_PATH explicitly." >&2
  exit 2
fi
if [[ -n "${MODEL_LORA_ADAPTER_PATH}" ]]; then
  MODEL_LORA_ADAPTER_PATH="${MODEL_LORA_ADAPTER_PATH}" LORA_R="${LORA_R}" LORA_ALPHA="${LORA_ALPHA}" python - <<'PY'
import json
import os
import sys
from pathlib import Path

adapter = Path(os.environ["MODEL_LORA_ADAPTER_PATH"])
config_path = adapter / "adapter_config.json"
weights_path = adapter / "adapter_model.safetensors"
if not weights_path.is_file() or weights_path.stat().st_size <= 0:
    print(f"MODEL_LORA_ADAPTER_PATH has no nonempty adapter_model.safetensors: {adapter}", file=sys.stderr)
    raise SystemExit(2)
cfg = json.loads(config_path.read_text())
expected_r = int(os.environ["LORA_R"])
expected_alpha = int(os.environ["LORA_ALPHA"])
actual_r = int(cfg.get("r", -1))
actual_alpha = int(cfg.get("lora_alpha", -1))
if actual_r != expected_r or actual_alpha != expected_alpha:
    print(
        "LoRA adapter config mismatch: "
        f"expected r={expected_r}/alpha={expected_alpha}, "
        f"got r={actual_r}/alpha={actual_alpha} at {config_path}",
        file=sys.stderr,
    )
    raise SystemExit(2)
PY
fi

export PYTHONHASHSEED=${PYTHONHASHSEED:-${SEED}}
if [[ -n "${TRACE_DIR}" ]]; then
  export COGRAPH_V32_TRACE_DIR="${TRACE_DIR}"
  export COGRAPH_V32_RUN_ID="${RUN_ID}"
  export COGRAPH_V32_TRACE_FAIL_LOUD=${COGRAPH_V32_TRACE_FAIL_LOUD:-1}
fi

HYDRA_ARGS=()
if [[ "${CFG_ONLY:-0}" == "1" ]]; then
  HYDRA_ARGS+=(--cfg job)
fi

OVERRIDES=(
  "data.train_files=${TRAIN_FILE}"
  "data.val_files=${VAL_FILE}"
  "data.train_batch_size=${TRAIN_BATCH_SIZE}"
  "data.val_batch_size=${VAL_BATCH_SIZE}"
  "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.prompt_key=prompt"
  "data.reward_fn_key=data_source"
  "data.truncation=error"
  "data.filter_overlong_prompts=${FILTER_OVERLONG_PROMPTS}"
  "data.shuffle=${DATA_SHUFFLE}"
  "data.seed=${DATA_SEED}"
  "data.dataloader_num_workers=0"

  "+ray_kwargs.ray_init.runtime_env.env_vars.OMP_NUM_THREADS=\"${OMP_NUM_THREADS}\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.MKL_NUM_THREADS=\"${MKL_NUM_THREADS}\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.OPENBLAS_NUM_THREADS=\"${OPENBLAS_NUM_THREADS}\""
  "+ray_kwargs.ray_init.runtime_env.env_vars.NUMEXPR_NUM_THREADS=\"${NUMEXPR_NUM_THREADS}\""

  "actor_rollout_ref.model.path=${MODEL}"
  "actor_rollout_ref.model.tokenizer_path=${MODEL}"
  "actor_rollout_ref.model.hf_config_path=${MODEL}"
  "actor_rollout_ref.model.trust_remote_code=false"
  "actor_rollout_ref.model.enable_gradient_checkpointing=true"
  "actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}"
  "actor_rollout_ref.model.lora_rank=${LORA_R}"
  "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
  "actor_rollout_ref.model.target_modules=all-linear"
  "actor_rollout_ref.model.lora.rank=${LORA_R}"
  "actor_rollout_ref.model.lora.alpha=${LORA_ALPHA}"
  "actor_rollout_ref.model.lora.target_modules=[linear_qkv,linear_proj,linear_fc1,linear_fc2]"
  "actor_rollout_ref.model.lora.merge=false"

  "actor_rollout_ref.actor.optim.lr=${LR}"
  "actor_rollout_ref.actor.optim.weight_decay=0.0"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}"
  "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.actor.use_dynamic_bsz=${ACTOR_USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.actor.ppo_epochs=1"
  "actor_rollout_ref.actor.shuffle=${ACTOR_SHUFFLE}"
  "actor_rollout_ref.actor.data_loader_seed=${ACTOR_DATA_LOADER_SEED}"
  "actor_rollout_ref.actor.use_kl_loss=${ACTOR_USE_KL_LOSS}"
  "actor_rollout_ref.actor.kl_loss_coef=${ACTOR_KL_LOSS_COEF}"
  "actor_rollout_ref.actor.kl_loss_type=${ACTOR_KL_LOSS_TYPE}"
  "actor_rollout_ref.actor.use_torch_compile=false"
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}"
  "actor_rollout_ref.actor.fsdp_config.seed=${ACTOR_FSDP_SEED}"
  "actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD}"
  "+actor_rollout_ref.actor.fsdp_config.grad_offload=${ACTOR_GRAD_OFFLOAD}"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD}"
  "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]"
  "actor_rollout_ref.actor.checkpoint.load_contents=[model,optimizer,extra]"

  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.mode=async"
  "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
  "actor_rollout_ref.rollout.temperature=0.9"
  "actor_rollout_ref.rollout.top_p=0.95"
  "actor_rollout_ref.rollout.top_k=-1"
  "actor_rollout_ref.rollout.do_sample=true"
  "+actor_rollout_ref.rollout.engine_kwargs.vllm.seed=${ROLLOUT_SEED}"
  "actor_rollout_ref.rollout.val_kwargs.n=${VAL_ROLLOUT_N}"
  "actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMPERATURE}"
  "actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P}"
  "actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K}"
  "actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_DO_SAMPLE}"
  "actor_rollout_ref.rollout.dtype=bfloat16"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEMORY_UTILIZATION}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP_SIZE}"
  "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}"
  "actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS}"
  "actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LENGTH}"
  "actor_rollout_ref.rollout.response_length=${MAX_RESPONSE_LENGTH}"
  "actor_rollout_ref.rollout.calculate_log_probs=false"
  "actor_rollout_ref.rollout.logprobs_mode=null"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1"
  "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${ROLLOUT_LOG_PROB_USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.rollout.load_format=auto"
  "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MB}"
  "+actor_rollout_ref.rollout.enable_sleep_mode=${ENABLE_SLEEP_MODE}"
  "+actor_rollout_ref.rollout.checkpoint_manager_class=cograph_r1.trainer.v31_verl_compat.CoGraphV31CheckpointEngineManager"
  "actor_rollout_ref.rollout.agent.num_workers=${AGENT_NUM_WORKERS}"
  "actor_rollout_ref.rollout.agent.default_agent_loop=cograph_v32"
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=configs/verl/agent_loop_v32.yaml"

  "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${REF_LOG_PROB_USE_DYNAMIC_BSZ}"
  "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_LOG_PROB_MAX_TOKEN_LEN_PER_GPU}"
  "actor_rollout_ref.ref.fsdp_config.seed=${REF_FSDP_SEED}"
  "actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD}"

  "algorithm.adv_estimator=grpo"
  "algorithm.norm_adv_by_std_in_grpo=true"
  "algorithm.use_kl_in_reward=false"

  "critic.enable=false"
  "reward.reward_model.enable=false"

  "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
  "trainer.total_epochs=${TOTAL_EPOCHS}"
  "trainer.val_before_train=false"
  "trainer.test_freq=${TEST_FREQ}"
  "trainer.save_freq=${SAVE_FREQ}"
  "trainer.n_gpus_per_node=${N_GPUS}"
  "trainer.nnodes=1"
  "trainer.logger=[console]"
  "trainer.project_name=${PROJECT_NAME}"
  "trainer.experiment_name=${EXP_NAME}"
  "trainer.default_local_dir=${OUT_DIR}"
  "trainer.rollout_data_dir=${ROLLOUT_DIR}"
  "trainer.resume_mode=${RESUME_MODE}"
  "trainer.max_actor_ckpt_to_keep=${MAX_ACTOR_CKPT_TO_KEEP}"
  "trainer.max_critic_ckpt_to_keep=${MAX_CRITIC_CKPT_TO_KEEP}"
  "trainer.balance_batch=${BALANCE_BATCH}"
  "trainer.use_v1=false"

  "+cograph_v32.data_dir=${DATA_DIR}"
  "+cograph_v32.step_max_tokens=${STEP_MAX_TOKENS}"
  "+cograph_v32.t_max=${T_MAX}"
  "+cograph_v32.source_k=${SOURCE_K}"
  "+cograph_v32.graph_k=${GRAPH_K}"
  "+cograph_v32.lambda_b_graph=${LAMBDA_B_GRAPH}"
  "+cograph_v32.graph_potential_gamma=${GRAPH_POTENTIAL_GAMMA}"
  "+cograph_v32.alpha_cost=${ALPHA_COST}"
  "+cograph_v32.beta_violation=${BETA_VIOLATION}"
  "+cograph_v32.q_src_epsilon=${Q_SRC_EPSILON}"
  "+cograph_v32.reward_stage=${REWARD_STAGE}"
  "+cograph_v32.hard_gate_terminal_reward=${HARD_GATE_TERMINAL_REWARD}"
  "+cograph_v32.require_closed_chain_graph_reward=${REQUIRE_CLOSED_CHAIN_GRAPH_REWARD}"
  "+cograph_v32.method=${METHOD}"
  "+cograph_v32.ablation=${ABLATION}"
  "+cograph_v32.eval_split=${EVAL_SPLIT}"
  "+cograph_v32.kg_setting=${KG_SETTING}"
  "+cograph_v32.seed=${SEED}"
  "+cograph_v32.checkpoint=${MODEL}"
  "+cograph_v32.retriever_config_hash=${RETRIEVER_CONFIG_HASH}"
  "+cograph_v32.text_retriever_config_hash=${TEXT_RETRIEVER_CONFIG_HASH}"
  "+cograph_v32.graph_retriever_config_hash=${GRAPH_RETRIEVER_CONFIG_HASH}"
  "+cograph_v32.prompt_formatter_hash=${PROMPT_FORMATTER_HASH}"
  "+cograph_v32.scorer_version=${SCORER_VERSION}"
  "+cograph_v32.candidate_bank_path=${CANDIDATE_BANK}"
  "+cograph_v32.candidate_manifest_path=${CANDIDATE_MANIFEST}"
)

if [[ -n "${ATTN_IMPLEMENTATION}" ]]; then
  OVERRIDES+=("+actor_rollout_ref.model.override_config.attn_implementation=${ATTN_IMPLEMENTATION}")
fi
if [[ -n "${MODEL_LORA_ADAPTER_PATH}" ]]; then
  OVERRIDES+=(
    "actor_rollout_ref.model.lora_adapter_path=${MODEL_LORA_ADAPTER_PATH}"
    "+cograph_v32.model_lora_adapter_path=${MODEL_LORA_ADAPTER_PATH}"
  )
fi
OVERRIDES+=(
  "+cograph_v32.auto_model_lora_adapter=${AUTO_MODEL_LORA_ADAPTER}"
  "+cograph_v32.require_model_lora_adapter=${REQUIRE_MODEL_LORA_ADAPTER}"
)

python -m verl.trainer.main_ppo "${HYDRA_ARGS[@]}" "${OVERRIDES[@]}" "$@"
