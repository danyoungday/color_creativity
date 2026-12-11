"""Test setup: CPU only (vLLM is never started), offline Hugging Face cache, repo root importable."""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # tests never touch a GPU
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if "HF_HOME" not in os.environ and os.path.isdir("/home/danyoungday/hf_cache"):
    os.environ["HF_HOME"] = "/home/danyoungday/hf_cache"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """Qwen3 tokenizer (Qwen3-1.7B shares Qwen3-8B's); skipped when it is not in the local cache."""
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"Qwen3 tokenizer not cached: {exc}")
