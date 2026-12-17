#!/bin/bash
# Metis inference on HARD-X.
set -eu -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

usage() {
    cat <<'EOF'
usage: run_bench_metis.sh [options]

  --model-dir DIR    HF-format model dir        (default: models/Metis-8B-RL)
  --results-dir DIR  output root; writes DIR/hardx_result.jsonl
  --gpu ID           index of the single GPU to use          (default: 0)
  --api-port N       vLLM server port                                   (default: 8051)
  --tool-port N      verl_tool tool-server port                         (default: 30051)
  --workers N        parallel client workers                         (default: 16)
  --limit N          only the first N samples (smoke test)
  --max-turns N      max assistant turns, incl. the answer turn         (default: 5)
  --overwrite        allow overwriting an existing result file
  --idk-prompt       append the "if unsure answer I don't know + give a reason" guideline to the system prompt
  --keep-server      do not shut the servers down at the end
  --dry-run          check envs/data/images, print the plan, start nothing

examples:
  bash inference/Metis/run_bench_metis.sh --gpu 3
  bash inference/Metis/run_bench_metis.sh --model-dir models/rotus_metis --results-dir results/metis_rotus

Paths default to the repository layout and can be set with environment variables:
  DATA_ROOT (data/), DATA_PATH, VERL_REPO (train/verl), METIS_REPO (train/metis), VLLM_ENV_DIR, VERL_ENV_DIR
EOF
}

# ---------------------------------------------------------------- defaults
MODEL_DIR="$REPO_ROOT/models/Metis-8B-RL"
GPU=0      # GPU index, not a count (one GPU is used)
API_PORT=8051; TOOL_PORT=30051; MAX_TURNS=5
TAG=metis
# METIS_SEARCH=1 -> paper prompt WITH text/image search tools (tool_type=metis, no --disable_search).
#   Without SERPER_API_KEY / METIS_IMAGE_SEARCH_CACHE the search calls just return an error/no-result observation.
if [ "${METIS_SEARCH:-0}" = 1 ]; then TOOL_TYPE=metis; SEARCH_FLAG=""; else TOOL_TYPE=metis_code; SEARCH_FLAG="--disable_search"; fi
DATA_PATH="${DATA_PATH:-$DATA_ROOT/verl/metis/HARD-X.json}"   # from scripts/prepare_data.py --model metis
INFERENCE_PY="$SCRIPT_DIR/inference_metis.py"

worker_cmd() {  # <start> <end> <output>   (runs in a background subshell)
    cd "$SCRIPT_DIR"
    METIS_REPO_PATH="$METIS_REPO" "$VERL_PY" "$INFERENCE_PY" \
        --data_path "$DATA_PATH" --image_base_dir "$DATA_ROOT/images" --output_path "$3" \
        --api_base "http://localhost:${API_PORT}/v1" \
        --tool_server_url "$TOOL_SERVER_URL" \
        --max_turns "$MAX_TURNS" --temperature 0.0 \
        $SEARCH_FLAG \
        --extra_system_prompt "${EXTRA_SYSTEM_PROMPT:-}" \
        --start_idx "$1" --end_idx "$2"
}

# ---------------------------------------------------------------- servers
start_servers() {
    local VLLM_LOG=/tmp/vllm_server_bench_metis_${API_PORT}.log TOOL_LOG=/tmp/tool_server_bench_metis_${TOOL_PORT}.log
    local TOOL_LOG_DIR=/tmp/tool-server-logs-bench-metis-${TOOL_PORT} attempt pid TOOL_HOST ready=0

    # ---- vLLM server (skip if one is already serving on API_PORT)
    if curl -s -f -m 3 "http://localhost:${API_PORT}/v1/models" > /dev/null 2>&1; then
        log "vLLM server already running on :$API_PORT -- reusing it (serving: $(curl -s "http://localhost:${API_PORT}/v1/models" | "$VERL_PY" -I -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])'))"
    else
        log "Starting vLLM server on GPU $GPU, port $API_PORT ..."
        mkdir -p "$HOME/.cache/bench_torchinductor" "$HOME/.cache/bench_triton"
        TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/bench_torchinductor" TRITON_CACHE_DIR="$HOME/.cache/bench_triton" \
        VLLM_BATCH_INVARIANT=1 CUDA_VISIBLE_DEVICES=$GPU \
        setsid "$VLLM_BIN" serve "$MODEL_DIR" \
            --served-model-name metis \
            --port "$API_PORT" \
            --gpu-memory-utilization 0.85 \
            --max-model-len 20000 \
            --limit-mm-per-prompt '{"image": 10}' \
            --trust-remote-code \
            --seed 42 \
            --attention-backend TRITON_ATTN \
            > "$VLLM_LOG" 2>&1 &
        pid=$!; SERVER_PIDS="$SERVER_PIDS $pid"
        log "vLLM PID $pid (log: $VLLM_LOG)"
        wait_for_http "http://localhost:${API_PORT}/v1/models" 450 "$pid" "$VLLM_LOG" "vLLM server" || exit 1
    fi

    # ---- verl_tool tool server, no-search tool set (metis_code)
    TOOL_HOST=$(hostname -I | awk '{print $1}')
    if curl -s -f -m 3 "http://${TOOL_HOST}:${TOOL_PORT}/health" > /dev/null 2>&1; then
        log "Tool server already running on :$TOOL_PORT -- reusing it."
        ready=1
    else
        # serve.py picks internal worker ports with a check-then-bind probe (race) -> retry on a new port
        for attempt in 1 2 3; do
            log "Starting tool server (tool_type=$TOOL_TYPE), attempt $attempt, port $TOOL_PORT ..."
            PYTHONPATH="${METIS_REPO}:${PYTHONPATH:-}" \
            setsid "$VERL_PY" -m verl_tool.servers.serve \
                --host "$TOOL_HOST" --port "$TOOL_PORT" \
                --tool_type "$TOOL_TYPE" --workers_per_tool 16 --max_concurrent_requests 256 --log_level info \
                --log_directory "$TOOL_LOG_DIR" \
                > "$TOOL_LOG" 2>&1 &
            pid=$!
            if wait_for_http "http://${TOOL_HOST}:${TOOL_PORT}/health" 90 "$pid" "$TOOL_LOG" "tool server"; then
                SERVER_PIDS="$SERVER_PIDS $pid"; ready=1; break
            fi
            stop_group "$pid"
            TOOL_PORT=$((TOOL_PORT + 1 + RANDOM % 5))
        done
    fi
    [ "$ready" = 1 ] || die "tool server failed to start after 3 attempts (see $TOOL_LOG)"
    TOOL_SERVER_URL="http://${TOOL_HOST}:${TOOL_PORT}/get_observation"
}

# ---------------------------------------------------------------- main
parse_args "$@"
log "Checking environments..."
check_envs
resolve_model_dir
[ -d "$METIS_REPO/verl_tool" ] || die "verl_tool not found under METIS_REPO=$METIS_REPO"
[ -f "$METIS_REPO/examples/infer/metis_agent_common.py" ] || die "metis_agent_common.py not found under $METIS_REPO/examples/infer"
echo "  prompt     : Metis $([ "$TOOL_TYPE" = metis ] && echo "WITH search (tool_type=metis)" || echo "no-search (tool_type=metis_code, --disable_search)")"

prepare_data
print_plan
if [ "$DRY_RUN" = 1 ]; then log "--dry-run: nothing started."; exit 0; fi

install_cleanup
TOOL_SERVER_URL=""
start_servers

FAIL=0
run_hardx || FAIL=1
finish "$FAIL"
exit "$FAIL"
