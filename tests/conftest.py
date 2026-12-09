"""Test setup: CPU only, offline Hugging Face cache, repo root importable."""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # tests never touch a GPU
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if "HF_HOME" not in os.environ and os.path.isdir("/home/danyoungday/hf_cache"):
    os.environ["HF_HOME"] = "/home/danyoungday/hf_cache"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """Qwen3 tokenizer (Qwen3-1.7B shares Qwen3-8B's); skipped when it is not in the local cache."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"Qwen3 tokenizer not cached: {exc}")


def synthetic_probs(k: int, seed: int = 0, root_off: float = 0.1, row_off: float = 0.2, copy: float = 0.15):
    """A small random 'table': skewed root row, Dirichlet rows with some copy-the-example mass."""
    rng = np.random.default_rng(seed)
    p = np.zeros((k + 1, k))
    p[0] = rng.dirichlet(np.full(k, 0.3)) * (1 - root_off)
    for r in range(1, k + 1):
        row = rng.dirichlet(np.full(k, 0.2)) * (1 - row_off - copy)
        row[r - 1] += copy
        p[r] = row
    off = 1.0 - p.sum(axis=1)
    return p, off
