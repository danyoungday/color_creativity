"""run.py config parsing: every shipped config must parse, keep its strings verbatim, and accept overrides."""
import glob
import os

import pytest
import yaml

import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = sorted(glob.glob(os.path.join(ROOT, "configs", "**", "*.yaml"), recursive=True))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: os.path.relpath(p, ROOT))
def test_shipped_config_parses_verbatim(path):
    with open(path) as f:
        file_cfg = yaml.safe_load(f)
    cfg = run.parse_config(["--config", path])
    for key, val in file_cfg.items():
        assert cfg[key] == val, key
    for key, val in run.DEFAULTS[file_cfg["stage"]].items():
        if key not in file_cfg:
            assert cfg[key] == val, key


def test_overrides_are_yaml_and_extra_keys_allowed():
    path = os.path.join(ROOT, "configs", "table", "qwen3_8b.yaml")
    cfg = run.parse_config(["--config", path, "--score_batch_size", "128", "--temperatures", "[0.7, 1.0]",
                            "--not_a_default", "3"])
    assert cfg["score_batch_size"] == 128
    assert cfg["temperatures"] == [0.7, 1.0]
    assert cfg["not_a_default"] == 3
    assert isinstance(cfg["one_shot_prompt"], str) and "{example}" in cfg["one_shot_prompt"]
