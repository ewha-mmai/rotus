#!/bin/bash
# GRPO training of DeepEyesV2 with the Rotus reward.
#
# Usage:
#   JUDGE_SERVER=http://localhost:18901/v1 bash examples/grpo_trainer/Rotus/run_deepeyesv2.sh [extra hydra overrides]

set -eo pipefail

# ==================== Paths ====================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERL_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"        # train/verl
REPO_ROOT="$(cd "$VERL_ROOT/../.." && pwd)"           # repository root
DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"

MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/DeepEyesV2_7B_1031}"
TRAIN_DATA="${TRAIN_DATA:-$DATA_ROOT/verl/deepeyesv2/HARD.json}"
VAL_DATA="${VAL_DATA:-$DATA_ROOT/verl/deepeyesv2/HARD-val.json}"
REWARD_FN_PATH="${REWARD_FN_PATH:-$VERL_ROOT/verl/utils/reward_score/rotus.py}"
TOOL_CONFIG_PATH="${TOOL_CONFIG_PATH:-$VERL_ROOT/examples/grpo_trainer/config/tool_config/deepeyesv2_coding_tool_config_local_pool.yaml}"

# ==================== Experiment ====================
PROJECT_NAME="${PROJECT_NAME:-rotus}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-rotus_deepeyesv2}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/outputs/$EXPERIMENT_NAME}"
CKPT_DIR="${CKPT_DIR:-$OUTPUT_DIR/checkpoints}"
LOG_DIR="$OUTPUT_DIR/logs"
RAY_TMP_DIR="${RAY_TMP_DIR:-/tmp/ray_rotus_deepeyesv2}"

# ==================== Environment ====================
VERL_PYTHON="${VERL_PYTHON:-${CONDA_PREFIX:+$CONDA_PREFIX/bin/}python3}"
export JUDGE_SERVER="${JUDGE_SERVER:-http://localhost:18901/v1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3,4,5,6}"   # GPU 0 is left for the judge server
N_GPUS="${N_GPUS:-6}"
NNODES="${NNODES:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$REPO_ROOT/cache/triton}"
export VLLM_ATTENTION_BACKEND=TRITON_ATTN

# ==================== Hyperparameters ====================
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-24}"
N_ROLLOUT="${N_ROLLOUT:-8}"
MINI_BATCH_SIZE="${MINI_BATCH_SIZE:-12}"
LR="${LR:-1e-6}"
KL_COEF="${KL_COEF:-0.01}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-20000}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
MAX_TURNS="${MAX_TURNS:-5}"
REWARD_WORKERS="${REWARD_WORKERS:-16}"

cd "$VERL_ROOT"
mkdir -p "$CKPT_DIR" "$LOG_DIR" "$TRITON_CACHE_DIR"
ulimit -n 65535

# ==================== Tool server (code execution) ====================
POOL_HOST="${POOL_HOST:-127.0.0.1}"
POOL_PORT="${POOL_PORT:-28950}"
POOL_WORKERS="${POOL_WORKERS:-16}"                       
POOL_CREATION_WORKERS="${POOL_CREATION_WORKERS:-4}"     
POOL_MAX_SESSIONS="${POOL_MAX_SESSIONS:-224}"           
POOL_KERNEL_MEMORY_LIMIT_MB="${POOL_KERNEL_MEMORY_LIMIT_MB:-0}"      
POOL_KERNEL_RSS_LIMIT_MB="${POOL_KERNEL_RSS_LIMIT_MB:-10240}"        
POOL_KERNEL_RSS_CHECK_INTERVAL="${POOL_KERNEL_RSS_CHECK_INTERVAL:-0.5}"
export LOCAL_KERNEL_POOL_URL="http://${POOL_HOST}:${POOL_PORT}"      

"$VERL_PYTHON" -m verl.tools.utils.local_kernel_pool_server \
    --host "$POOL_HOST" \
    --port "$POOL_PORT" \
    --workers "$POOL_WORKERS" \
    --creation_workers "$POOL_CREATION_WORKERS" \
    --max_sessions "$POOL_MAX_SESSIONS" \
    --kernel_memory_limit_mb "$POOL_KERNEL_MEMORY_LIMIT_MB" \
    --kernel_rss_limit_mb "$POOL_KERNEL_RSS_LIMIT_MB" \
    --kernel_rss_check_interval "$POOL_KERNEL_RSS_CHECK_INTERVAL" \
    --log_level info \
    > "$LOG_DIR/tool_server.log" 2>&1 &
TOOL_SERVER_PID=$!

cleanup() {
    kill "$TOOL_SERVER_PID" 2>/dev/null || true
    wait "$TOOL_SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

for ((i = 1; i <= 60; i++)); do
    curl -s -f -m 3 "${LOCAL_KERNEL_POOL_URL}/health" > /dev/null 2>&1 && break
    if ! kill -0 "$TOOL_SERVER_PID" 2>/dev/null || [ "$i" -eq 60 ]; then
        echo "ERROR: tool server did not start. See $LOG_DIR/tool_server.log"; exit 1
    fi
    sleep 2
done
echo "[INFO] Tool server ready at ${LOCAL_KERNEL_POOL_URL}"

# ==================== Training ====================
set -x
"$VERL_PYTHON" -m verl.trainer.main_ppo \
    --config-path="$VERL_ROOT/examples/grpo_trainer/config" \
    --config-name='multiturn_grpo' \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
    data.max_response_length="${MAX_RESPONSE_LENGTH}" \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    data.return_multi_modal_inputs=False \
    data.image_key=images \
    \
    reward_model.use_reward_loop=False \
    reward_model.reward_manager=rotus \
    +reward_model.reward_kwargs.num_workers="${REWARD_WORKERS}" \
    +reward_model.reward_kwargs.max_turns="${MAX_TURNS}" \
    custom_reward_function.path="${REWARD_FN_PATH}" \
    custom_reward_function.name="compute_score" \
    +custom_reward_function.reward_kwargs.tool_tag="code" \
    \
    actor_rollout_ref.hybrid_engine=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    \
    actor_rollout_ref.actor.optim.lr="${LR}" \
    actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BATCH_SIZE}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24096 \
    actor_rollout_ref.actor.clip_ratio_low=0.20 \
    actor_rollout_ref.actor.clip_ratio_high=0.30 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n="${N_ROLLOUT}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=24096 \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns="${MAX_TURNS}" \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="${TOOL_CONFIG_PATH}" \
    actor_rollout_ref.rollout.multi_turn.format="code_block" \
    +actor_rollout_ref.rollout.multi_turn.sandbox_role="user" \
    +actor_rollout_ref.rollout.multi_turn.stop_words='["</answer>", "</code>"]' \
    \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=24096 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.nnodes="${NNODES}" \
    trainer.save_freq=20 \
    trainer.test_freq=20 \
    +trainer.compact_val_metrics=True \
    trainer.total_epochs=3 \
    \
    +ray_kwargs.ray_init.runtime_env.env_vars.JUDGE_SERVER="${JUDGE_SERVER}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.LOCAL_KERNEL_POOL_URL="${LOCAL_KERNEL_POOL_URL}" \
    +ray_kwargs.ray_init.num_cpus=48 \
    +ray_kwargs.ray_init.object_store_memory=21474836480 \
    +ray_kwargs.ray_init._temp_dir="${RAY_TMP_DIR}" \
    "$@" 2>&1 | tee "$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"
