#!/bin/bash
# Run one stage on this machine without Slurm (the local twin of submit.slurm). Everything but the config lives in
# the config; any extra `--key value` flags are passed through to run.py:
#     bash run_local.sh configs/table/qwen3_8b.yaml                              # foreground, one GPU
#     nohup bash run_local.sh configs/table/qwen3_8b.yaml > /dev/null 2>&1 &     # survives logout; tail the log
#     GPUS=0,1,2,3 nohup bash run_local.sh configs/table/qwen3_8b.yaml > /dev/null 2>&1 &   # table on 4 GPUs
#
# Python: $PYTHON if set, else the repo's .venv if it exists, else `python` on PATH (e.g. the activated conda env).
# GPUs (nvidia-smi numbering): GPUS=a,b,... (table stage only) scores one shard of the row chunks per GPU, then runs
# the finishing pass (assemble + validate) on the first. Without GPUS: $CUDA_VISIBLE_DEVICES if set, else the one GPU
# with the least memory in use.
# Caches default to /data/danyoungday (the root disk here is nearly full); override CACHE_ROOT, HF_HOME, ... as in
# submit.slurm. Output goes to the terminal and to logs/<config dir>_<config name>-<timestamp>.log. The first line
# of the log says how to stop the run and every process it started.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

CONFIG="${1:-}"
if [[ -z "$CONFIG" ]]; then
    echo "usage: [GPUS=0,1,...] bash run_local.sh <config.yaml> [--key value ...]" >&2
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

export CUDA_DEVICE_ORDER=PCI_BUS_ID  # CUDA indices = nvidia-smi indices
IFS=, read -ra GPU_LIST <<< "${GPUS:-}"
if (( ${#GPU_LIST[@]} == 0 )); then
    if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi > /dev/null; then
        CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
            | sort -t, -k2 -n -s | head -1 | cut -d, -f1 | tr -d ' ')
    fi
    GPU_LIST=("${CUDA_VISIBLE_DEVICES:-}")
elif (( ${#GPU_LIST[@]} > 1 )); then
    STAGE=$("$PY" -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get("stage"))' "$CONFIG")
    if [[ "$STAGE" != table ]]; then
        echo "GPUS with more than one GPU only splits the table stage; $CONFIG is stage '$STAGE'" >&2
        exit 2
    fi
fi

# Caches. Set before torch/transformers import. Same variables as submit.slurm, rooted on /data by default.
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

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

mkdir -p logs
LOG="logs/$(basename "$(dirname "$CONFIG")")_$(basename "${CONFIG%.*}")-$(date +%Y%m%d-%H%M%S).log"
GPU_DESC=$(IFS=,; echo "${GPU_LIST[*]}")
echo "[run_local] $(date '+%F %T') on $(hostname), GPU ${GPU_DESC:-none}, HF_HOME $HF_HOME, log $LOG;" \
     "stop with: kill -- -$(ps -o pgid= $$ | tr -d ' ')" | tee -a "$LOG"
"$PY" -c 'import sys, torch, transformers; print("[run_local] python", sys.executable, "torch", torch.__version__,
          "transformers", transformers.__version__)' 2>&1 | tee -a "$LOG"

# Every run.py runs in the background so that stopping this script (Ctrl-C, kill) also stops them.
pids=()
cleanup() { if (( ${#pids[@]} )); then kill "${pids[@]}" 2> /dev/null || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT TERM

start() {  # start <gpu> <log prefix> [run.py args...]
    local gpu="$1" tag="$2"
    shift 2
    CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u run.py --config "$CONFIG" "$@" \
        > >(sed -u "s/^/$tag/" | tee -a "$LOG") 2>&1 &
    pids+=($!)
}

wait_all() {  # nonzero if any started run.py failed
    local failed=0 p
    for p in "${pids[@]}"; do wait "$p" || failed=1; done
    pids=()
    return "$failed"
}

N=${#GPU_LIST[@]}
if (( N > 1 )); then
    for k in "${!GPU_LIST[@]}"; do
        start "${GPU_LIST[$k]}" "[shard $k] " "$@" --n_shards "$N" --shard "$k"
    done
    if ! wait_all; then
        echo "[run_local] a shard failed (see above); rerunning the same command resumes from the saved chunks" \
            | tee -a "$LOG"
        exit 1
    fi
    echo "[run_local] all $N shards done; finishing pass (assemble + validate) on GPU ${GPU_LIST[0]}" | tee -a "$LOG"
fi
start "${GPU_LIST[0]}" "" "$@"
wait_all
