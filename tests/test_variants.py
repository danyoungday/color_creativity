from color_creativity.parse import parse
from color_creativity.prompts import render_rows
from color_creativity.table import tokenize_candidates
from color_creativity.variants import apply_case, build_candidates, surface_variants
from color_creativity.xkcd import xkcd_names

FULL_SPEC = {"variant_cases": ["lower", "sentence", "title", "upper"], "variant_hyphen": True, "variant_gray": True,
             "variant_trailing": ["", "."], "variant_bold": True}


def test_every_variant_round_trips():
    names = xkcd_names()
    ids, texts = build_candidates(names, FULL_SPEC)
    bad = [(names[i], t) for i, t in zip(ids, texts) if parse(t) != i]
    assert not bad, bad[:10]


def test_candidates_grouped_and_sized():
    names = xkcd_names()
    ids, texts = build_candidates(names, {})
    assert ids == sorted(ids) and set(ids) == set(range(len(names)))
    assert len(texts) == len(set(zip(ids, texts)))
    assert 6_000 < len(texts) < 20_000, len(texts)


def test_case_patterns():
    assert apply_case("robin's egg blue", "title") == "Robin's Egg Blue"
    assert apply_case("blue/green", "title") == "Blue/Green"
    assert apply_case("light blue", "sentence") == "Light blue"
    assert "Light-Gray." in surface_variants("light grey")


def test_tokenization_is_stable_after_every_prompt(qwen_tokenizer):
    names = xkcd_names()
    cfg = {"enable_thinking": False}
    prompts = render_rows(qwen_tokenizer, names, [0, 1, 500, 949], cfg)
    assert prompts[0].endswith("<think>\n\n</think>\n\n")
    _, texts = build_candidates(names, FULL_SPEC)
    cand = tokenize_candidates(qwen_tokenizer, texts, "<|im_end|>", check_prefixes=prompts)  # asserts inside
    im_end = qwen_tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert all(c[-1] == im_end for c in cand)
    assert max(len(c) for c in cand) <= 16
