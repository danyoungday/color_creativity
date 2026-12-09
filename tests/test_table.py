"""Stage 1 on CPU with a tiny random Qwen3 model (real tokenizer): math, fast-vs-slow scoring, and a full run."""
import json
import os

import numpy as np
import pytest
import torch

from color_creativity.table import main as table_main
from color_creativity.table import name_logp, score_row, tempered_token_logprobs, tokenize_candidates
from color_creativity.tableio import is_done, load_table


def test_tempered_token_logprobs_matches_softmax():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(37, 11, generator=g) * 3
    targets = torch.randint(0, 11, (37,), generator=g)
    temps = [0.5, 1.0, 1.7]
    got = tempered_token_logprobs(logits, targets, temps, chunk=8)
    for i, t in enumerate(temps):
        want = torch.log_softmax(logits / t, dim=-1).gather(1, targets[:, None]).squeeze(1)
        torch.testing.assert_close(got[i], want, atol=1e-5, rtol=1e-5)


def test_name_logp_sums_variants():
    var = np.log(np.array([[0.1, 0.2, 0.05, 0.3]]))
    out = name_logp(var, np.array([0, 2]))
    np.testing.assert_allclose(np.exp(out), [[0.3, 0.35]])


@pytest.fixture(scope="module")
def tiny_model_dir(qwen_tokenizer, tmp_path_factory):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512,
                      tie_word_embeddings=True)
    model = Qwen3ForCausalLM(cfg)
    path = tmp_path_factory.mktemp("tiny_qwen3")
    model.save_pretrained(path)
    qwen_tokenizer.save_pretrained(path)
    return str(path)


def test_kv_reuse_matches_full_sequences(qwen_tokenizer, tiny_model_dir):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir, dtype=torch.float32).eval()
    prompt = qwen_tokenizer.apply_chat_template([{"role": "user", "content": "Name a color."}], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
    texts = ["Teal", "Light blue", "light grey green.", "BLUE/GREEN", "Robin's Egg Blue"]
    cand = tokenize_candidates(qwen_tokenizer, texts, "<|im_end|>", [prompt])
    order = np.argsort([len(c) for c in cand], kind="stable")
    prefix = qwen_tokenizer.encode(prompt, add_special_tokens=False)
    fast = score_row(model, prefix, cand, order, [0.7, 1.0], 2, True, "cpu")
    slow = score_row(model, prefix, cand, order, [0.7, 1.0], 3, False, "cpu")
    np.testing.assert_allclose(fast, slow, atol=1e-4)
    assert np.all(fast < 0)


def test_table_stage_end_to_end_on_cpu(tiny_model_dir, tmp_path, capsys):
    cfg = {
        "stage": "table", "table_name": "tiny", "model_name": tiny_model_dir, "model_revision": None,
        "dtype": "float32", "device": "cpu", "attn_implementation": "sdpa", "enable_thinking": False,
        "root_prompt": "Name a color. Reply with only the color name.",
        "one_shot_prompt": "Name a color. Here is an example: {example}. Reply with only the color name.",
        "example_case": "sentence", "end_of_turn": "<|im_end|>", "temperatures": [0.7, 1.0],
        "variant_cases": ["lower", "sentence", "title", "upper"], "variant_hyphen": True, "variant_gray": True,
        "variant_trailing": ["", "."], "variant_bold": False, "score_batch_size": 16, "kv_reuse": True,
        "check_kv_reuse_rows": 1, "checkpoint_every": 2, "max_rows": None, "max_names": 6,
        "validation_samples_root": 12, "validation_example_rows": 2, "validation_samples_per_row": 6,
        "validation_batch_size": 6, "max_new_tokens": 6, "seed": 0, "output_directory": str(tmp_path),
        "overwrite": False,
    }
    out = table_main(cfg)
    assert is_done(out)
    t = load_table(out)
    assert t.logp.shape == (2, 7, 6) and t.n_rows == t.n_names + 1
    for temp in (0.7, 1.0):
        p, off = t.probs(temp)
        assert np.all(p >= 0) and np.all(off >= 0)
        np.testing.assert_allclose(p.sum(axis=1) + off, 1.0, atol=1e-9)
    with open(os.path.join(out, "validation.json")) as f:
        report = json.load(f)
    assert report["summary"]["n_rows_checked"] == 3
    assert report["kv_reuse_check"]["max_abs_logp_diff"] < 1e-3
    assert len(os.listdir(os.path.join(out, "rows"))) == 4  # rows 0-1, 2-3, 4-5, 6
    capsys.readouterr()
    assert table_main(cfg) == out  # finished tables are not recomputed
    assert "nothing to do" in capsys.readouterr().out
    with pytest.raises(RuntimeError):  # a different config may not reuse the same directory's checkpoints
        os.remove(os.path.join(out, "DONE"))
        table_main({**cfg, "temperatures": [1.0]})


def test_sharded_scoring_matches_single_process(tiny_model_dir, tmp_path, capsys):
    base = {
        "stage": "table", "table_name": "tiny", "model_name": tiny_model_dir, "dtype": "float32", "device": "cpu",
        "root_prompt": "Name a color. Reply with only the color name.",
        "one_shot_prompt": "Name a color. Here is an example: {example}. Reply with only the color name.",
        "temperatures": [0.7, 1.0], "score_batch_size": 16, "check_kv_reuse_rows": 0, "checkpoint_every": 2,
        "max_names": 6, "validation_samples_root": 0,
    }
    single = load_table(table_main({**base, "output_directory": str(tmp_path / "single")}))

    cfg = {**base, "output_directory": str(tmp_path / "sharded")}
    out = table_main({**cfg, "n_shards": 2, "shard": 1})
    rows = os.path.join(out, "rows")
    assert sorted(os.listdir(rows)) == ["rows_0002_0004.npz", "rows_0006_0007.npz"]  # chunks 1 and 3
    assert not is_done(out)
    table_main({**cfg, "n_shards": 2, "shard": 0})
    assert len(os.listdir(rows)) == 4 and not is_done(out)
    capsys.readouterr()
    table_main(cfg)  # finishing pass: scores nothing, assembles
    assert "done in" not in capsys.readouterr().out
    sharded = load_table(out)
    np.testing.assert_array_equal(sharded.logp, single.logp)
    with pytest.raises(ValueError):
        table_main({**cfg, "n_shards": 2, "shard": 2})
