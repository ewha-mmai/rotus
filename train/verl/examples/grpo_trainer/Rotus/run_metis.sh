#!/bin/bash
# GRPO training of Metis with the Rotus reward.
#
# Usage:
#   JUDGE_SERVER=http://localhost:18901/v1 bash examples/grpo_trainer/Rotus/run_metis.sh [extra hydra overrides]

set -eo pipefail

# ==================== Paths ====================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"        # train/verl
REPO_ROOT="$(cd "$VERL_ROOT/../.." && pwd)"           # repository root
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"

METIS_ROOT="${METIS_ROOT:-$REPO_ROOT/train/metis}"       # Metis code (verl + verl_tool)
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/Metis-8B-RL}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_ROOT/verl/metis/HARD.parquet}"
VAL_DATA="${VAL_DATA:-$DATA_ROOT/verl/metis/HARD-val.parquet}"
REWARD_FN_PATH="${REWARD_FN_PATH:-$VERL_ROOT/verl/utils/reward_score/rotus.py}"

# ==================== Experiment ====================
PROJECT_NAME="${PROJECT_NAME:-rotus}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-rotus_metis}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/$EXPERIMENT_NAME}"
CKPT_DIR="${CKPT_DIR:-$OUTPUT_DIR/checkpoints}"
LOG_DIR="$OUTPUT_DIR/logs"
RAY_TMP_DIR="${RAY_TMP_DIR:-/tmp/ray_rotus_metis}"

# ==================== Environment ====================
VERL_PYTHON="${VERL_PYTHON:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}python3}"
export JUDGE_SERVER="${JUDGE_SERVER:-http://localhost:18901/v1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6}"   # GPU 0 is left for the judge server
N_GPUS="${N_GPUS:-6}"
NNODES="${NNODES:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$REPO_ROOT/cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$REPO_ROOT/cache/torchinductor}"
export PYTHONPATH="$METIS_ROOT/verl:$METIS_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CODE_DIR="$METIS_ROOT/verl"
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export VLLM_USE_V1=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_memory_usage_threshold=0.95
export RAY_memory_monitor_refresh_ms=500

# ==================== Hyperparameters ====================
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
N_ROLLOUT="${N_ROLLOUT:-8}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-12}"
LR="${LR:-3e-6}"
KL_COEF="${KL_COEF:-0.015}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-18432}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_TURNS="${MAX_TURNS:-5}"
REWARD_WORKERS="${REWARD_WORKERS:-32}"
MAX_TOKEN_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

cd "$METIS_ROOT"
mkdir -p "$CKPT_DIR" "$LOG_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$OUTPUT_DIR/rollout_data" "$OUTPUT_DIR/val_data"
ulimit -n 65535

# ==================== Tool server (code execution) ====================
TOOL_SERVER_HOST="${TOOL_SERVER_HOST:-$(hostname -i | awk '{print $1}')}"
TOOL_SERVER_PORT="${TOOL_SERVER_PORT:-$(shuf -i 30000-31000 -n 1)}"
export METIS_SESSION_DIR="${METIS_SESSION_DIR:-/tmp/metis_sessions_$EXPERIMENT_NAME}"
export METIS_KERNEL_RSS_LIMIT_MB="${METIS_KERNEL_RSS_LIMIT_MB:-10240}"               
export METIS_KERNEL_RSS_CHECK_INTERVAL="${METIS_KERNEL_RSS_CHECK_INTERVAL:-0.5}"
TOOL_SERVER_URL="http://${TOOL_SERVER_HOST}:${TOOL_SERVER_PORT}"
mkdir -p "$METIS_SESSION_DIR"
ACTION_STOP_TOKENS_FILE="$(mktemp "$METIS_SESSION_DIR/action_stop_tokens.XXXXXX")"
echo -n '</tool_call>' > "$ACTION_STOP_TOKENS_FILE"

"$VERL_PYTHON" -m verl_tool.servers.serve \
    --host "$TOOL_SERVER_HOST" \
    --port "$TOOL_SERVER_PORT" \
    --tool_type "metis_code" \
    --workers_per_tool 16 \
    --log_level info \
    > "$LOG_DIR/tool_server.log" 2>&1 &
TOOL_SERVER_PID=$!

cleanup() {
    rm -f "$ACTION_STOP_TOKENS_FILE"
    kill "$TOOL_SERVER_PID" 2>/dev/null || true
    wait "$TOOL_SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

for ((i = 1; i <= 60; i++)); do
    curl -s -f -m 3 "${TOOL_SERVER_URL}/health" > /dev/null 2>&1 && break
    if ! kill -0 "$TOOL_SERVER_PID" 2>/dev/null || [ "$i" -eq 60 ]; then
        echo "ERROR: tool server did not start. See $LOG_DIR/tool_server.log"; exit 1
    fi
    sleep 2
done
echo "[INFO] Tool server ready at ${TOOL_SERVER_URL}"

# ==================== Training ====================
set -x
"$VERL_PYTHON" -m verl_tool.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=False \
    data.filter_overlong_prompts_workers=8 \
    data.truncation='error' \
    data.image_patch_size=16 \
    data.dataloader_num_workers=8 \
    \
    reward_model.launch_reward_fn_async=True \
    reward_model.reward_manager=rotus \
    +reward_model.reward_kwargs.num_workers="${REWARD_WORKERS}" \
    +reward_model.reward_kwargs.max_turns="${MAX_TURNS}" \
    custom_reward_function.path="${REWARD_FN_PATH}" \
    custom_reward_function.name="compute_score" \
    +custom_reward_function.reward_kwargs.tool_tag="tool_call" \
    +custom_reward_function.reward_kwargs.cot_tag="reason" \
    \
    ++actor_rollout_ref.nccl_timeout=3600 \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.trust_remote_code=True \
    \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.optim.lr_warmup_steps=-1 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_TOKEN_LEN}" \
    actor_rollout_ref.actor.clip_ratio_low=0.20 \
    actor_rollout_ref.actor.clip_ratio_high=0.30 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n="${N_ROLLOUT}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enable_prefix_caching=True \
    actor_rollout_ref.rollout.max_num_seqs=2048 \
    actor_rollout_ref.rollout.max_num_batched_tokens=65536 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN}" \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    \
    actor_rollout_ref.agent.enable_agent=True \
    actor_rollout_ref.agent.enable_mtrl=True \
    actor_rollout_ref.agent.max_turns="$((MAX_TURNS - 1))" \
    actor_rollout_ref.agent.tool_server_url="${TOOL_SERVER_URL}/get_observation" \
    actor_rollout_ref.agent.tool_call_timeout=400 \
    actor_rollout_ref.agent.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    actor_rollout_ref.agent.max_start_length="${MAX_PROMPT_LENGTH}" \
    actor_rollout_ref.agent.max_response_length="${MAX_RESPONSE_LENGTH}" \
    actor_rollout_ref.agent.max_action_length=4096 \
    actor_rollout_ref.agent.max_obs_length=2048 \
    actor_rollout_ref.agent.max_concurrent_trajectories=256 \
    actor_rollout_ref.agent.mask_observations=True \
    actor_rollout_ref.agent.additional_eos_token_ids="[151645]" \
    actor_rollout_ref.agent.action_stop_tokens="${ACTION_STOP_TOKENS_FILE}" \
    \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="${MAX_TOKEN_LEN}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
    \
    trainer.val_before_train=True \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.default_hdfs_dir=null \
    trainer.resume_mode=auto \
    trainer.rollout_data_dir="${OUTPUT_DIR}/rollout_data" \
    trainer.validation_data_dir="${OUTPUT_DIR}/val_data" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    +trainer.compact_val_metrics=True \
    trainer.total_epochs=3 \
    \
    +ray_kwargs.ray_init.runtime_env.env_vars.JUDGE_SERVER="${JUDGE_SERVER}" \
    +ray_kwargs.ray_init._temp_dir="${RAY_TMP_DIR}" \
    "$@" 2>&1 | tee "$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
