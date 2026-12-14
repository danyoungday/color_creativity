"""Entrypoint. Everything but the config lives in the config:

    bash run_local.sh configs/search/qwen3_8b_n8.yaml          # GPU (run_local.sh sets caches, picks a GPU, logs)
    python run.py --config configs/search/qwen3_8b_n8.yaml     # the same, in the current environment

Two-pass parse like reward_passk/train_reward.py: built-in defaults < config file < command-line flags. Any key can
be overridden as `--key value` (values are parsed as YAML, so `--n 6` and `--budget 1000` work).
"""
import argparse
import sys

import yaml

from nqueens.llm import EXAMPLE_PROMPT, ROOT_PROMPT

DEFAULTS = {
    "search": {
        "output_directory": "/data/danyoungday/results/nqueens",
        "model_name": "Qwen/Qwen3-8B",
        "model_revision": None,
        "n": 8,
        "enable_thinking": False,
        "temperature": 1.0,           # pure temperature sampling: no top-p / top-k truncation
        "top_p": 1.0,
        "top_k": 0,                   # 0 = off
        "max_tokens": 64,             # per reply; thinking on needs ~16k
        "answer_tokens": 256,         # thinking on: tokens to answer after hitting max_tokens mid-thought; 0 = off
        "root_prompt": ROOT_PROMPT,
        "example_prompt": EXAMPLE_PROMPT,
        "selection_policy": "uniform",
        "budget": 10000,              # model calls
        "batch_size": 64,             # parents selected (from the tree as of the batch start) per vLLM call
        "stop_when_complete": True,   # stop once every solution has been found
        "checkpoint_every": 20,       # batches between output writes
        "seed": 0,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.85,
        "max_model_len": 4096,
        "overwrite": False,
    },
}
REQUIRED = {"search": ["experiment_name"]}


def parse_config(argv=None) -> dict:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, rest = pre.parse_known_args(argv)
    file_cfg = {}
    if pre_args.config:
        with open(pre_args.config) as f:
            file_cfg = yaml.safe_load(f) or {}
    stage = file_cfg.get("stage")
    for i, tok in enumerate(rest):  # allow --stage on the command line too
        if tok == "--stage" and i + 1 < len(rest):
            stage = rest[i + 1]
    if stage not in DEFAULTS:
        sys.exit(f"config must set `stage` to one of {sorted(DEFAULTS)} (got {stage!r})")
    cfg = {**DEFAULTS[stage], **file_cfg, "stage": stage}

    # No defaults on the override parser: argparse runs `type` on string defaults too, and yaml.safe_load turns a
    # config string such as "... example: {example}. ..." into a mapping or a parse error. Only flags actually given
    # are parsed, then laid over the config.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     argument_default=argparse.SUPPRESS)
    parser.add_argument("--config", type=str)
    for key in cfg:
        parser.add_argument(f"--{key}", type=yaml.safe_load)
    reserved = set(cfg) | {"config", "help"}
    extra = [t[2:].split("=")[0] for t in rest if t.startswith("--") and t[2:].split("=")[0] not in reserved]
    for key in extra:  # keys not in defaults or the file are still allowed as overrides
        parser.add_argument(f"--{key}", type=yaml.safe_load)
    args = {**cfg, **vars(parser.parse_args(argv))}
    args.pop("config", None)
    missing = [k for k in REQUIRED[stage] if args.get(k) in (None, "")]
    if missing:
        sys.exit(f"stage {stage!r} needs {missing} in the config")
    return args


def main(argv=None):
    cfg = parse_config(argv)
    print("[run] config:\n" + yaml.safe_dump(cfg, sort_keys=False), flush=True)
    from nqueens.search import main as stage_main

    return stage_main(cfg)


if __name__ == "__main__":
    main()
