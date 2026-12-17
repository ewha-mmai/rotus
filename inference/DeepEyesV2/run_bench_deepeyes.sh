#!/bin/bash
# DeepEyesV2 inference on HARD-X.
set -eu -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

usage() {
    cat <<'EOF'
usage: run_bench_deepeyes.sh --model-dir DIR [options]

  --model-dir DIR    merged HF-format DeepEyesV2 checkpoint            (required); a single merged_* subdir is picked automatically
  --results-dir DIR  output root; writes DIR/hardx_result.jsonl
  --gpu ID           index of the single GPU to use             (default: 0)
  --api-port N       vLLM server port                                   (default: 8017)
  --tool-port N      local_kernel_pool_server port                      (default: 28954)
  --workers N        parallel client workers                         (default: 16)
  --limit N          only the first N samples (smoke test)
  --max-turns N      max assistant turns, incl. the answer turn         (default: 5)
  --overwrite        allow overwriting an existing result file
  --idk-prompt       append the "if unsure answer I don't know + give a reason" guideline to the system prompt
  --keep-server      do not shut the servers down at the end
  --dry-run          check envs/data/images, print the plan, start nothing

examples:
  bash inference/DeepEyesV2/run_bench_deepeyes.sh --model-dir models/DeepEyesV2_7B_1031 --gpu 3
  bash inference/DeepEyesV2/run_bench_deepeyes.sh --model-dir models/rotus_deepeyesv2 --results-dir results/deepeyesv2_rotus

Paths default to the repository layout and can be set with environment variables:
  DATA_ROOT (data/), DATA_PATH, VERL_REPO (train/verl), METIS_REPO (train/metis), VLLM_ENV_DIR, VERL_ENV_DIR
EOF
}

# ---------------------------------------------------------------- defaults
MODEL_DIR=""      # required
GPU=0      # GPU index, not a count (one GPU is used)
API_PORT=8017; TOOL_PORT=28954; MAX_TURNS=5
TAG=deepeyes
DATA_PATH="${DATA_PATH:-$DATA_ROOT/verl/deepeyesv2/HARD-X.json}"   # from scripts/prepare_data.py --model deepeyesv2
INFERENCE_PY="$SCRIPT_DIR/inference_deepeyesv2.py"
POOL_HOST=127.0.0.1

worker_cmd() {  # <start> <end> <output>   (runs in a background subshell)
    cd "$SCRIPT_DIR"
    VERL_REPO="$VERL_REPO" "$VERL_PY" "$INFERENCE_PY" \
        --data_path "$DATA_PATH" --image_base_dir "$DATA_ROOT/images" --output_path "$3" \
        --api_base "http://localhost:${API_PORT}/v1" \
        --code_sandbox_url "http://${POOL_HOST}:${TOOL_PORT}/run_jupyter" \
        --max_turns "$MAX_TURNS" \
        --extra_system_prompt "${EXTRA_SYSTEM_PROMPT:-}" \
        --start_idx "$1" --end_idx "$2"
}

# ---------------------------------------------------------------- servers
start_servers() {
    local VLLM_LOG=/tmp/vllm_server_bench_deepeyes_${API_PORT}.log POOL_LOG=/tmp/kernel_pool_server_bench_deepeyes_${TOOL_PORT}.log
    local pid pool_workers pool_sessions

    # ---- local_kernel_pool_server (code sandbox). max_sessions must exceed the number of workers,
    #      otherwise live kernels get LRU-evicted mid-trajectory.
    pool_workers=$((WORKERS + 4)); pool_sessions=$((WORKERS + 8))
    if curl -s -f -m 3 "http://${POOL_HOST}:${TOOL_PORT}/health" > /dev/null 2>&1; then
        log "local_kernel_pool_server already running on :$TOOL_PORT -- reusing it."
    else
        log "Starting local_kernel_pool_server on :$TOOL_PORT ($pool_workers workers, $pool_sessions sessions) ..."
        ( cd "$VERL_REPO" && exec setsid "$VERL_PY" -m verl.tools.utils.local_kernel_pool_server \
            --host "$POOL_HOST" --port "$TOOL_PORT" \
            --workers "$pool_workers" --max_sessions "$pool_sessions" --log_level info ) > "$POOL_LOG" 2>&1 &
        pid=$!; SERVER_PIDS="$SERVER_PIDS $pid"
        wait_for_http "http://${POOL_HOST}:${TOOL_PORT}/health" 60 "$pid" "$POOL_LOG" "local_kernel_pool_server" || exit 1
    fi

    # ---- vLLM server
    if curl -s -f -m 3 "http://localhost:${API_PORT}/v1/models" > /dev/null 2>&1; then
        log "vLLM server already running on :$API_PORT -- reusing it (serving: $(curl -s "http://localhost:${API_PORT}/v1/models" | "$VERL_PY" -I -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])'))"
        return 0
    fi
    log "Starting vLLM server on GPU $GPU, port $API_PORT ..."
    mkdir -p "$HOME/.cache/bench_torchinductor" "$HOME/.cache/bench_triton"
    TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/bench_torchinductor" TRITON_CACHE_DIR="$HOME/.cache/bench_triton" \
    VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=$GPU \
    setsid "$VLLM_PY" -m vllm.entrypoints.openai.api_server \
        --model "$MODEL_DIR" \
        --port "$API_PORT" \
        --trust-remote-code \
        --max-model-len 20000 \
        --gpu-memory-utilization 0.8 \
        --dtype auto \
        --seed 42 \
        --attention-backend TRITON_ATTN \
        > "$VLLM_LOG" 2>&1 &
    pid=$!; SERVER_PIDS="$SERVER_PIDS $pid"
    log "vLLM PID $pid (log: $VLLM_LOG)"
    wait_for_http "http://localhost:${API_PORT}/v1/models" 450 "$pid" "$VLLM_LOG" "vLLM server" || exit 1
}

# ---------------------------------------------------------------- main
parse_args "$@"
[ -n "$MODEL_DIR" ] || { usage; die "--model-dir is required for DeepEyesV2"; }
log "Checking environments..."
check_envs
resolve_model_dir
[ -f "$VERL_REPO/verl/tools/utils/local_kernel_pool_server.py" ] || die "local_kernel_pool_server.py not found under VERL_REPO=$VERL_REPO"

prepare_data
print_plan
if [ "$DRY_RUN" = 1 ]; then log "--dry-run: nothing started."; exit 0; fi

install_cleanup
start_servers

FAIL=0
run_hardx || FAIL=1
finish "$FAIL"
exit "$FAIL"
