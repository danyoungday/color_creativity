#!/bin/bash
# One-time environment setup for a clone of this repo (CPU only; safe on a login node).
#
#     bash setup_env.sh                    # create .venv from requirements.lock.txt
#     bash setup_env.sh --download-models  # ... and download the Qwen3 models into $HF_HOME
#
# requirements.lock.txt is the frozen result of requirements.txt (vllm 0.11.0 / torch 2.8.0+cu128 /
# transformers 4.57.6), so every machine gets the same versions. Override the interpreter with PYTHON=...
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

DOWNLOAD=0
for arg in "$@"; do
    case "$arg" in
        --download-models) DOWNLOAD=1 ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

PY="${PYTHON:-python3}"
if [[ ! -x .venv/bin/python ]]; then
    "$PY" -m venv .venv
fi
.venv/bin/pip install -U pip
if [[ -f requirements.lock.txt ]]; then
    .venv/bin/pip install -r requirements.lock.txt
else
    .venv/bin/pip install -r requirements.txt
fi
.venv/bin/pip check

if [[ "$DOWNLOAD" == 1 ]]; then
    export HF_HOME="${HF_HOME:-/home/danyoungday/hf_cache}"
    for model in Qwen/Qwen3-8B Qwen/Qwen3-1.7B; do
        .venv/bin/hf download "$model"
    done
fi
echo "environment ready: $(.venv/bin/python -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "transformers", transformers.__version__)' 2>/dev/null | tail -1)"
