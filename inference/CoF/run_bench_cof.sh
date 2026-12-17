#!/bin/bash
# CoF (Chain-of-Focus) inference on HARD-X.
set -eu -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../common.sh"

usage() {
    cat <<'EOF'
usage: run_bench_cof.sh [options]

  --model-dir DIR    HF-format CoF checkpoint   (default: models/CoF-rl-model-7b)
  --results-dir DIR  output root; writes DIR/hardx_result.jsonl
  --gpu ID           index of the single GPU to use            (default: 0)
  --api-port N       vLLM server port                                   (default: 8016)
  --workers N        parallel client workers                         (default: 16)
  --limit N          only the first N samples (smoke test)
  --max-turns N      max assistant turns, incl. the answer turn         (default: 5)
  --overwrite        allow overwriting an existing result file
  --idk-prompt       append the "if unsure answer I don't know + give a reason" guideline to the system prompt
  --keep-server      do not shut the vLLM server down at the end
  --dry-run          check envs/data/images, print the plan, start nothing

examples:
  bash inference/CoF/run_bench_cof.sh --gpu 3
  bash inference/CoF/run_bench_cof.sh --model-dir models/rotus_cof --results-dir results/cof_rotus

Paths default to the repository layout and can be set with environment variables:
  DATA_ROOT (data/), DATA_PATH, VERL_REPO (train/verl), METIS_REPO (train/metis), VLLM_ENV_DIR, VERL_ENV_DIR
EOF
}

# ---------------------------------------------------------------- defaults
MODEL_DIR="$REPO_ROOT/models/CoF-rl-model-7b"
GPU=0      # GPU index, not a count (one GPU is used)
API_PORT=8016; TOOL_PORT="-"; MAX_TURNS=5      # TOOL_PORT unused (no tool server)
TAG=cof
DATA_PATH="${DATA_PATH:-$DATA_ROOT/verl/cof/HARD-X.json}"   # from scripts/prepare_data.py --model cof
INFERENCE_PY="$SCRIPT_DIR/inference_cof.py"
SCALEUP_FACTOR=2; ENLARGE_FACTOR=1.5; MIN_RESOLUTION=112   # matches training / vllm_inference.py defaults

worker_cmd() {  # <start> <end> <output>   (runs in a background subshell)
    cd "$SCRIPT_DIR"
    "$VERL_PY" "$INFERENCE_PY" \
        --data_path "$DATA_PATH" --image_base_dir "$DATA_ROOT/images" --output_path "$3" \
        --api_base "http://localhost:${API_PORT}/v1" \
        --max_turns "$MAX_TURNS" \
        --extra_system_prompt "${EXTRA_SYSTEM_PROMPT:-}" \
        --scaleup_factor "$SCALEUP_FACTOR" --enlarge_factor "$ENLARGE_FACTOR" --min_resolution "$MIN_RESOLUTION" \
        --start_idx "$1" --end_idx "$2"
}

# ---------------------------------------------------------------- servers
start_servers() {
    local VLLM_LOG=/tmp/vllm_server_bench_cof_${API_PORT}.log pid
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
        --gpu-memory-utilization "${GPU_MEM_UTIL:-0.9}" \
        --dtype auto \
        --seed 42 \
        --attention-backend TRITON_ATTN \
        --limit-mm-per-prompt '{"image": 10}' \
        > "$VLLM_LOG" 2>&1 &
    pid=$!; SERVER_PIDS="$SERVER_PIDS $pid"
    log "vLLM PID $pid (log: $VLLM_LOG)"
    wait_for_http "http://localhost:${API_PORT}/v1/models" 450 "$pid" "$VLLM_LOG" "vLLM server" || exit 1
}

# ---------------------------------------------------------------- main
parse_args "$@"
log "Checking environments..."
check_envs
resolve_model_dir

prepare_data
print_plan
if [ "$DRY_RUN" = 1 ]; then log "--dry-run: nothing started."; exit 0; fi

install_cleanup
start_servers

FAIL=0
run_hardx || FAIL=1
finish "$FAIL"
exit "$FAIL"
