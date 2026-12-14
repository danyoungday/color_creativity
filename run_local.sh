#!/bin/bash
# Run on this machine without Slurm (the local twin of submit.slurm). Two forms:
#     bash run_local.sh <config.yaml> [--key value ...]    # python run.py --config <config.yaml> [--key value ...]
#     bash run_local.sh <script.py> [args ...]             # python <script.py> [args ...], e.g. analysis/baseline/check_strength.py
#     nohup bash run_local.sh configs/search/qwen3_8b_n8.yaml > /dev/null 2>&1 &     # survives logout; tail the log
#     GPUS=0,1,2,3,6,7 bash run_local.sh analysis/baseline/check_strength.py [args ...]      # one shard per GPU, then merge
#
# Python: $PYTHON if set, else the repo's .venv if it exists, else `python` on PATH (e.g. the activated conda env).
# GPU (nvidia-smi numbering): $CUDA_VISIBLE_DEVICES if set, else the one GPU with the least memory in use.
# GPUS=a,b,... with several GPUs (scripts only, e.g. analysis/baseline/check_strength.py): starts one process per GPU with
# `--n_shards N --shard k`, waits for all of them, then runs `--n_shards N --merge` with no GPU. This is a shared
# machine: list only GPUs nobody else is using (check nvidia-smi).
# Caches default to /data/danyoungday (the root disk here is nearly full); override CACHE_ROOT, HF_HOME, ... as in
# submit.slurm. Output goes to the terminal and to logs/<config dir>_<config name>-<timestamp>.log (scripts:
# logs/<script name>-<timestamp>.log); with several GPUs each line starts with [gpu k]. The first line of the log
# says how to stop the run and every process it started.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TARGET="${1:-}"
if [[ -z "$TARGET" ]]; then
    echo "usage: bash run_local.sh <config.yaml | script.py> [args ...]" >&2
    exit 2
fi
shift

if [[ -n "${PYTHON:-}" ]]; then
    PY="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
    PY=.venv/bin/python
else
    PY=python
fi

if [[ "$TARGET" == *.py ]]; then
    CMD=("$TARGET" "$@")
    LOG_NAME="$(basename "${TARGET%.*}")"
else
    CMD=(run.py --config "$TARGET" "$@")
    LOG_NAME="$(basename "$(dirname "$TARGET")")_$(basename "${TARGET%.*}")"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices
IFS=, read -ra GPU_LIST <<< "${GPUS:-}"
if (( ${#GPU_LIST[@]} == 0 )); then
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi > /dev/null; then
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
            | sort -t, -k2 -n -s | head -1 | cut -d, -f1 | tr -d ' ')
    fi
    GPU_LIST=("${CUDA_VISIBLE_DEVICES:-}")
elif (( ${#GPU_LIST[@]} > 1 )) && [[ "$TARGET" != *.py ]]; then
    echo "GPUS with several GPUs splits a script that takes --n_shards/--shard/--merge (analysis/baseline/check_strength.py);" \
         "a search config runs on one GPU (GPUS=k or CUDA_VISIBLE_DEVICES=k)" >&2
    exit 2
fi
N=${#GPU_LIST[@]}

# Caches. Set before torch/vllm import. Same variables as submit.slurm, rooted on /data by default.
CACHE_ROOT="${CACHE_ROOT:-/data/danyoungday}"
export HF_HOME="${HF_HOME:-$CACHE_ROOT/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT/xdg_cache}"
export TMPDIR="${CC_TMPDIR:-$CACHE_ROOT/tmp}"
mkdir -p "$TMPDIR"

# vLLM's start-up compile (Triton) links against libcuda.so, but this machine's driver ships only libcuda.so.1 (no
# libcuda.so shortcut), so it fails with "ld: cannot find -lcuda". Without touching system files: keep the shortcut
# in a folder of our own and point Triton at it. Only processes started by this script see it.
if [[ -z "${TRITON_LIBCUDA_PATH:-}" ]]; then
    LIBCUDA1=$( (/sbin/ldconfig -p 2> /dev/null || true) | awk '$1 == "libcuda.so.1" && !n {print $NF; n = 1}')
    if [[ -n "$LIBCUDA1" && ! -e "$(dirname "$LIBCUDA1")/libcuda.so" ]]; then
        export TRITON_LIBCUDA_PATH="$CACHE_ROOT/libcuda"
        mkdir -p "$TRITON_LIBCUDA_PATH"
        ln -sfn "$LIBCUDA1" "$TRITON_LIBCUDA_PATH/libcuda.so"
        ln -sfn "$LIBCUDA1" "$TRITON_LIBCUDA_PATH/libcuda.so.1"
    fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Do not set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: it crashes vLLM's CUDA-graph allocator checkpoint.

mkdir -p logs
LOG="logs/${LOG_NAME}-$(date +%Y%m%d-%H%M%S).log"
GPU_DESC=$(IFS=,; echo "${GPU_LIST[*]}")
echo "[run_local] $(date '+%F %T') on $(hostname), GPU ${GPU_DESC:-none}, HF_HOME $HF_HOME, log $LOG;" \
     "stop with: kill -- -$(ps -o pgid= $$ | tr -d ' ')" | tee -a "$LOG"
echo "[run_local] $PY -u ${CMD[*]}" | tee -a "$LOG"
if [[ -n "${TRITON_LIBCUDA_PATH:-}" ]]; then
    echo "[run_local] TRITON_LIBCUDA_PATH=$TRITON_LIBCUDA_PATH" | tee -a "$LOG"
fi
"$PY" -c 'import sys; from importlib.metadata import version as v; print("[run_local] python", sys.executable,
          "vllm", v("vllm"), "torch", v("torch"), "transformers", v("transformers"))' 2>&1 | tee -a "$LOG"

# Every python process runs in the background so that stopping this script (Ctrl-C, kill) also stops them.
pids=()
cleanup() { if (( ${#pids[@]} )); then kill "${pids[@]}" 2> /dev/null || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM

start() {  # start <CUDA_VISIBLE_DEVICES> <line prefix> <python args...>
    local gpu="$1" tag="$2"
    shift 2
    if [[ -z "$tag" ]]; then
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$@" > >(tee -a "$LOG") 2>&1 &
    else  # prefix every line; progress-bar refreshes (\r) become lines of their own
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u "$@" \
            > >(awk -v p="$tag" 'BEGIN {RS = "[\r\n]+"} {print p $0; fflush()}' | tee -a "$LOG") 2>&1 &
    fi
    pids+=($!)
}

wait_all() {  # nonzero if any started process failed
    local failed=0 p
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
    pids=()
    return "$failed"
}

if (( N > 1 )); then
    for k in "${!GPU_LIST[@]}"; do
        start "${GPU_LIST[$k]}" "[gpu ${GPU_LIST[$k]}] " "${CMD[@]}" --n_shards "$N" --shard "$k"
    done
    if ! wait_all; then
        echo "[run_local] a shard failed (see above); rerunning the same command keeps the finished shards" \
            | tee -a "$LOG"
        exit 1
    fi
    echo "[run_local] all $N shards done; merging (no GPU)" | tee -a "$LOG"
    start "" "" "${CMD[@]}" --n_shards "$N" --merge
else
    start "${GPU_LIST[0]}" "" "${CMD[@]}"
fi
wait_all
