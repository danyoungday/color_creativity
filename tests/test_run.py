"""run.py config parsing: every shipped config must parse, keep its strings verbatim, and accept overrides."""
import glob
import os

import pytest
import yaml

import run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = sorted(p for p in glob.glob(os.path.join(ROOT, "configs", "**", "*.yaml"), recursive=True)
                 if os.sep + "seeds" + os.sep not in p)     # configs/seeds/: seed files of analysis/seeds/seed_yield.py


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
    path = os.path.join(ROOT, "configs", "search", "qwen3_8b_n8.yaml")
    cfg = run.parse_config(["--config", path, "--n", "6", "--top_p", "0.95", "--enable_thinking", "true",
                            "--not_a_default", "[1, 2]"])
    assert cfg["n"] == 6 and cfg["top_p"] == 0.95 and cfg["enable_thinking"] is True
    assert cfg["not_a_default"] == [1, 2]
    assert isinstance(cfg["example_prompt"], str) and "{example}" in cfg["example_prompt"]


def test_stage_required():
    with pytest.raises(SystemExit):
        run.parse_config(["--n", "6"])
