"""Entrypoint. Everything but the config lives in the config:

    python run.py --config configs/table/qwen3_8b.yaml            # stage: table    (GPU; normally via submit.slurm)
    python run.py --config configs/simulate/qwen3_8b_T1.0_uniform.yaml   # stage: simulate (CPU)

Two-pass parse like reward_passk/train_reward.py: built-in defaults < config file < command-line flags. Any key can
be overridden as `--key value` (values are parsed as YAML, so `--n_seeds 50` and `--e_grid "[0, 0.5, 1]"` work).
"""
import argparse
import sys

import yaml

DEFAULTS = {
    "table": {
        "output_directory": "/data/danyoungday/results/color_creativity",
        "model_revision": None,
        "dtype": "bfloat16",
        "device": "cuda",
        "attn_implementation": "sdpa",
        "enable_thinking": False,
        "root_prompt": "Name a color. Reply with only the color name.",
        "one_shot_prompt": "Name a color. Here is an example: {example}. Reply with only the color name.",
        "example_case": "sentence",
        "end_of_turn": "<|im_end|>",
        "temperatures": [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0],
        "variant_cases": ["lower", "sentence", "title", "upper"],
        "variant_hyphen": True,
        "variant_gray": True,
        "variant_trailing": ["", "."],
        "variant_bold": False,
        "score_batch_size": 512,
        "kv_reuse": True,
        "check_kv_reuse_rows": 0,
        "checkpoint_every": 50,
        "n_shards": 1,                # >1: score only chunks i % n_shards == shard (run_local.sh GPUS=... sets both)
        "shard": 0,
        "max_rows": None,
        "max_names": None,
        "validation_samples_root": 2000,
        "validation_example_rows": 20,
        "validation_samples_per_row": 100,
        "validation_batch_size": 500,
        "max_new_tokens": 16,
        "seed": 0,
        "overwrite": False,
    },
    "simulate": {
        "output_directory": "/data/danyoungday/results/color_creativity",
        "temperature": 1.0,
        "selection_policy": "uniform",
        "patience": 3,
        "samples_per_expansion": 1,
        "e_grid": [0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
        "budgets": [100, 1000, 10000, 100000],
        "n_seeds": 1000,
        "seed_offset": 0,
        "n_threads": None,
        "n_trace_seeds": 5,
        "trace_max_budget": 10000,
        "overwrite": False,
    },
}
REQUIRED = {"table": ["table_name", "model_name"], "simulate": ["table_dir", "experiment_name"]}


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
    if cfg["stage"] == "table":
        from color_creativity.table import main as stage_main
    else:
        from color_creativity.simulate import main as stage_main
    return stage_main(cfg)


if __name__ == "__main__":
    main()
