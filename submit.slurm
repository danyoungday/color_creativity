#!/bin/bash
# Slurm submit file for this repo. Everything but the config lives in the config:
#     sbatch submit.slurm configs/table/qwen3_8b.yaml
# Submit from the repo root -- logs/ below and the config path are both relative to it.
#
# Mirrors ../reward_passk/archie.slurm, made portable so a clone works on any of our A100 machines: the venv is
# this repo's own .venv (bash setup_env.sh), and every cache path can be overridden by exporting it before sbatch.
# One GPU is plenty: the table job is a single HF model doing teacher-forced scoring.

#SBATCH --job-name=color-creativity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -e

CONFIG="$1"
if [[ -z "$CONFIG" ]]; then
    echo "usage: sbatch submit.slurm <config.yaml>" >&2
    exit 2
fi

cd "$SLURM_SUBMIT_DIR"
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

# Caches. Set before torch/transformers import. Same locations as reward_passk by default.
CACHE_ROOT="${CACHE_ROOT:-/home/danyoungday}"
export HF_HOME="${HF_HOME:-$CACHE_ROOT/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_ROOT/vllm_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_ROOT/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_ROOT/torchinductor_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT/xdg_cache}"
export TMPDIR="${CC_TMPDIR:-$CACHE_ROOT/tmp}"
mkdir -p "$TMPDIR"

export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

# Do not set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True if vLLM is ever used here -- it crashes vLLM's
# CUDA-graph allocator checkpoint (see reward_passk).

PYTHONUNBUFFERED=1 exec python -u run.py --config "$CONFIG"
