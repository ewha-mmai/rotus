#!/bin/bash
# =============================================================================
# Shared config + helpers for run_bench_metis.sh / run_bench_cof.sh / run_bench_deepeyes.sh
#
# Environment convention used by ALL three models (change it here, once):
#   * vLLM server              -> $VLLM_ENV_DIR  (vllm 0.19.0, transformers 4.57.6)
#   * client / tool server /   -> $VERL_ENV_DIR  (verl env: openai, PIL, verl, verl_tool, ...)
#     code sandbox
# Each env var below can be overridden from the shell, e.g.
#   VLLM_ENV_DIR=/path/to/other_env bash run_bench_cof.sh
# =============================================================================

INFER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$INFER_ROOT/.." && pwd)"

CONDA_BASE="${CONDA_BASE:-$(conda info --base 2>/dev/null || true)}"
VLLM_ENV_DIR="${VLLM_ENV_DIR:-$CONDA_BASE/envs/vllm}"
VERL_ENV_DIR="${VERL_ENV_DIR:-$CONDA_BASE/envs/verl}"
EXPECT_VLLM_VERSION="${EXPECT_VLLM_VERSION:-0.19.0}"          # mismatch -> error
EXPECT_VLLM_ENV_TRANSFORMERS="${EXPECT_VLLM_ENV_TRANSFORMERS:-4.57.6}"  # mismatch -> warning

DATA_ROOT="${DATA_ROOT:-$REPO_ROOT/data}"
DEF_WORKERS=16
VERL_REPO="${VERL_REPO:-$REPO_ROOT/train/verl}"
METIS_REPO="${METIS_REPO:-$REPO_ROOT/train/metis}"

VLLM_PY="$VLLM_ENV_DIR/bin/python"
VLLM_BIN="$VLLM_ENV_DIR/bin/vllm"
VERL_PY="$VERL_ENV_DIR/bin/python"

log() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

pkg_version() {  # pkg_version <python> <package>
    "$1" -I -c "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))" "$2" 2>/dev/null || echo "missing"
}

check_envs() {
    [ -x "$VLLM_PY" ] || die "vLLM env python not found: $VLLM_PY"
    [ -x "$VERL_PY" ] || die "verl env python not found: $VERL_PY"
    local sv st sT cv cT
    sv=$(pkg_version "$VLLM_PY" vllm); sT=$(pkg_version "$VLLM_PY" torch); st=$(pkg_version "$VLLM_PY" transformers)
    cv=$(pkg_version "$VERL_PY" vllm); cT=$(pkg_version "$VERL_PY" torch)
    echo "  server env : $VLLM_ENV_DIR  (vllm $sv, torch $sT, transformers $st)"
    echo "  client env : $VERL_ENV_DIR  (vllm $cv [unused], torch $cT)"
    [ "$sv" = "$EXPECT_VLLM_VERSION" ] || die "server env has vllm $sv, expected $EXPECT_VLLM_VERSION (batch-invariant + --attention-backend TRITON_ATTN need it). Set VLLM_ENV_DIR/EXPECT_VLLM_VERSION to override."
    [ "$st" = "$EXPECT_VLLM_ENV_TRANSFORMERS" ] || echo "  WARNING: server env transformers is $st (expected $EXPECT_VLLM_ENV_TRANSFORMERS); outputs may differ from reference runs."
}

# Wait until URL answers. wait_for_http <url> <tries> <pid-or-empty> <logfile> <label>
wait_for_http() {
    local url=$1 tries=$2 pid=$3 logf=$4 label=$5 i
    for i in $(seq 1 "$tries"); do
        if curl -s -f -m 3 "$url" > /dev/null 2>&1; then log "$label is ready."; return 0; fi
        if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
            echo "ERROR: $label exited early. Last log lines ($logf):" >&2; tail -n 25 "$logf" >&2; return 1
        fi
        sleep 2
    done
    echo "ERROR: $label did not become ready in $((tries * 2))s. See $logf" >&2; return 1
}

# Stop a server started with setsid (whole process group). stop_group <pid>
stop_group() {
    local pid=$1 i
    [ -n "$pid" ] || return 0
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for i in $(seq 1 15); do kill -0 "$pid" 2>/dev/null || return 0; sleep 1; done
    kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
}

# ---------------------------------------------------------------- argument parsing
# Callers set defaults (MODEL_DIR, GPU, API_PORT, TOOL_PORT, MAX_TURNS) and a usage() function first.
RESULTS_ROOT=""; WORKERS_OVERRIDE=""; LIMIT=""
OVERWRITE=0; DRY_RUN=0; KEEP_SERVER=0; IDK_PROMPT=0; EXTRA_SYSTEM_PROMPT=""   # only set by --idk-prompt

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            -h|--help) usage; exit 0;;
            --overwrite) OVERWRITE=1; shift; continue;;
            --dry-run) DRY_RUN=1; shift; continue;;
            --keep-server) KEEP_SERVER=1; shift; continue;;
            --idk-prompt) IDK_PROMPT=1; shift; continue;;   # append the "I don't know" guideline (idk_prompt.txt) to the system prompt
        esac
        [ $# -ge 2 ] || die "missing value for $1 (see --help)"
        case "$1" in
            --model-dir) MODEL_DIR="$2";;
            --results-dir) RESULTS_ROOT="$2";;
            --gpu) GPU="$2";;
            --api-port) API_PORT="$2";;
            --tool-port) TOOL_PORT="$2";;
            --workers) WORKERS_OVERRIDE="$2";;
            --limit) LIMIT="$2";;
            --max-turns) MAX_TURNS="$2";;
            *) die "unknown option: $1 (see --help)";;
        esac
        shift 2
    done
    if [ "$IDK_PROMPT" = 1 ]; then
        [ -s "$INFER_ROOT/idk_prompt.txt" ] || die "idk_prompt.txt not found next to common.sh"
        EXTRA_SYSTEM_PROMPT="$(cat "$INFER_ROOT/idk_prompt.txt")"
    fi
    # relative paths given by the caller are relative to the current directory
    [ -z "$MODEL_DIR" ] || MODEL_DIR="$(realpath -m "$MODEL_DIR")"
    [ -z "$RESULTS_ROOT" ] || RESULTS_ROOT="$(realpath -m "$RESULTS_ROOT")"
    DATA_ROOT="$(realpath -m "$DATA_ROOT")"; DATA_PATH="$(realpath -m "$DATA_PATH")"
    VERL_REPO="$(realpath -m "$VERL_REPO")"; METIS_REPO="$(realpath -m "$METIS_REPO")"
}

# Count samples + verify every image resolves with the model's own resolve_image_path().
# validate_data <inference_py> <data_path> <image_base_dir>   -> sets N_SAMPLES
validate_data() {
    local out
    [ -f "$2" ] || die "data file not found: $2"
    if ! out=$("$VERL_PY" -I "$INFER_ROOT/check_bench_data.py" --py "$1" --data_path "$2" --image_base_dir "$3" 2>&1); then
        echo "$out" >&2; die "image check failed for $2"
    fi
    echo "  $out" | tail -n 1
    N_SAMPLES=$(echo "$out" | sed -n 's/.*samples=\([0-9]*\).*/\1/p' | tail -n 1)
}

# run_parallel <total> <workers> <output_path> <tag>
# The caller must define:  worker_cmd <start_idx> <end_idx> <worker_output_path>
# Sets RUN_FAILED (number of failed workers).
run_parallel() {
    local total=$1 workers=$2 out=$3 tag=$4 rdir
    rdir="$(dirname "$out")"
    local chunk i start end wout idx files=() pids=()
    mkdir -p "$rdir"
    rm -f "$rdir"/results_hardx_"${tag}"_worker*.jsonl
    chunk=$(( (total + workers - 1) / workers ))
    for i in $(seq 0 $((workers - 1))); do
        start=$((i * chunk)); end=$(((i + 1) * chunk))
        if [ "$end" -gt "$total" ]; then end=$total; fi
        if [ "$start" -ge "$total" ]; then break; fi
        wout="$rdir/results_hardx_${tag}_worker${i}.jsonl"
        log "  worker $i: samples $start ~ $end -> $wout"
        worker_cmd "$start" "$end" "$wout" > "/tmp/inference_${tag}${RUN_ID:+_$RUN_ID}_hardx_worker_${i}.log" 2>&1 &
        pids+=($!)
    done
    RUN_FAILED=0
    for idx in "${!pids[@]}"; do
        if wait "${pids[$idx]}"; then
            log "  worker $idx finished."
        else
            log "  worker $idx FAILED -> /tmp/inference_${tag}${RUN_ID:+_$RUN_ID}_hardx_worker_${idx}.log"
            RUN_FAILED=$((RUN_FAILED + 1))
        fi
    done
    shopt -s nullglob
    files=("$rdir"/results_hardx_"${tag}"_worker*.jsonl)
    shopt -u nullglob
    if [ ${#files[@]} -eq 0 ]; then log "  no worker output produced"; RUN_FAILED=$((RUN_FAILED + 1)); return 0; fi
    cat "${files[@]}" | "$VERL_PY" -I -c "
import sys, json
rows = [json.loads(l) for l in sys.stdin if l.strip()]
rows.sort(key=lambda x: x['index'])
for r in rows:
    print(json.dumps(r, ensure_ascii=False))
" > "$out"
    log "  merged $(wc -l < "$out") / $total results -> $out"
    if [ "$RUN_FAILED" -eq 0 ]; then rm -f "${files[@]}"; else log "  (worker files kept in $rdir because some workers failed)"; fi
}

# ---------------------------------------------------------------- shared main flow
# Callers must define: usage(), worker_cmd, and the variables SCRIPT_DIR, INFERENCE_PY, TAG, MODEL_DIR.

_need_number() { case "$2" in ''|*[!0-9]*) die "$1 must be a positive integer (got '$2')";; esac; }

_check_port() {  # _check_port <flag> <value>   (non-privileged TCP port)
    case "$2" in ''|*[!0-9]*) die "$1 must be a number (got '$2')";; esac
    if [ "$2" -lt 1024 ] || [ "$2" -gt 65535 ]; then
        die "$1 $2 is not usable: ports below 1024 need root. Use 1024-65535 (e.g. 8051)."
    fi
}

prepare_data() {  # -> TOTAL WORKERS OUTPUT_PATH
    _check_port --api-port "$API_PORT"
    if [ "$TOOL_PORT" != "-" ]; then _check_port --tool-port "$TOOL_PORT"; fi
    [ -n "$RESULTS_ROOT" ] || RESULTS_ROOT="$SCRIPT_DIR/results/$(basename "$(dirname "$MODEL_DIR")")_$(basename "$MODEL_DIR")"
    [ -z "$WORKERS_OVERRIDE" ] || _need_number --workers "$WORKERS_OVERRIDE"
    [ -z "$LIMIT" ] || _need_number --limit "$LIMIT"
    log "Checking HARD-X data..."
    validate_data "$INFERENCE_PY" "$DATA_PATH" "$DATA_ROOT/images"
    TOTAL=$N_SAMPLES
    if [ -n "$LIMIT" ] && [ "$LIMIT" -lt "$TOTAL" ]; then TOTAL=$LIMIT; fi
    WORKERS=${WORKERS_OVERRIDE:-$DEF_WORKERS}
    if [ "$WORKERS" -gt "$TOTAL" ]; then WORKERS=$TOTAL; fi
    OUTPUT_PATH="$RESULTS_ROOT/hardx_result.jsonl"
    if [ -s "$OUTPUT_PATH" ] && [ "$OVERWRITE" != 1 ]; then
        die "output already exists: $OUTPUT_PATH (use --overwrite or another --results-dir)"
    fi
}

print_plan() {
    echo "----------------------------------------------------------------"
    echo "  model dir    : $MODEL_DIR"
    echo "  gpu / ports  : GPU $GPU, vLLM :$API_PORT, aux :$TOOL_PORT"
    echo "  max turns    : $MAX_TURNS"
    echo "  results root : $RESULTS_ROOT"
    if [ -n "${EXTRA_SYSTEM_PROMPT:-}" ]; then echo "  extra system prompt: ON (idk guideline, ${#EXTRA_SYSTEM_PROMPT} chars appended to the system prompt)"; else echo "  extra system prompt: off"; fi
    printf "  HARD-X: %s samples, %s workers\n    data   : %s\n    output : %s\n" "$TOTAL" "$WORKERS" "$DATA_PATH" "$OUTPUT_PATH"
    echo "----------------------------------------------------------------"
}

run_hardx() {
    log "================ HARD-X: $TOTAL samples, $WORKERS workers ================"
    run_parallel "$TOTAL" "$WORKERS" "$OUTPUT_PATH" "$TAG"
    [ "$RUN_FAILED" -eq 0 ]
}

# Register cleanup that stops only the servers THIS run started (reused ones are left alone).
# Callers keep the pids in SERVER_PIDS (space separated, started with setsid).
SERVER_PIDS=""
_cleanup() {
    local p
    if [ "$KEEP_SERVER" = 1 ]; then [ -z "$SERVER_PIDS" ] || echo "Leaving servers running (--keep-server): pids $SERVER_PIDS"; return 0; fi
    for p in $SERVER_PIDS; do stop_group "$p"; done
}
install_cleanup() { trap _cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM; }

finish() {  # finish <fail-flag>
    echo ""
    if [ "$1" -eq 0 ]; then log "HARD-X inference finished."; else log "Finished with failures (see worker logs under /tmp/inference_${TAG}${RUN_ID:+_$RUN_ID}_*)."; fi
    echo "  output -> $OUTPUT_PATH"
}


resolve_model_dir() {
    local subs=()
    if [ ! -f "$MODEL_DIR/config.json" ]; then
        shopt -s nullglob; subs=("$MODEL_DIR"/merged_*/); shopt -u nullglob
        if [ ${#subs[@]} -eq 1 ] && [ -f "${subs[0]}config.json" ]; then
            MODEL_DIR="${subs[0]%/}"; log "using checkpoint subdir: $MODEL_DIR"
        elif [ ${#subs[@]} -gt 1 ]; then
            die "several merged_* dirs under $MODEL_DIR; pass one explicitly: ${subs[*]}"
        fi
    fi
    [ -f "$MODEL_DIR/config.json" ] || die "model dir has no config.json: $MODEL_DIR"
}
