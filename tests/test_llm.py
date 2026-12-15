"""QueensLLM.propose with a fake vLLM engine: budget forcing (no GPU, no vllm import)."""
from types import SimpleNamespace

import pytest

from nqueens.llm import FORCE_ANSWER, SEED_OFFSET_ANSWER, QueensLLM

FIRST = {  # seed % 3 -> first generation (text, finish_reason)
    0: ("<think>\nok\n</think>\n\n[2, 4, 1, 3]", "stop"),     # answered within the budget
    1: ("<think>\nstill going", "length"),                     # cut off while thinking -> forced
    2: ("<think>\nok\n</think>\n\n[3, 1,", "length"),          # cut off while answering -> continued
}


class FakeVLLM:
    def __init__(self, tok):
        self.tok, self.calls = tok, []

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append((prompts, params))
        force_ids = self.tok.encode(FORCE_ANSWER, add_special_tokens=False)
        outs = []
        for p, prm in zip(prompts, params):
            if isinstance(p, str):
                prompt_ids = self.tok.encode(p, add_special_tokens=False)
                text, finish = FIRST[prm["seed"] % 3]
            else:
                prompt_ids = p["prompt_token_ids"]
                forced = prompt_ids[-len(force_ids):] == force_ids
                text, finish = ("[3, 1, 4, 2]" if forced else " 4, 2]"), "stop"
            ids = self.tok.encode(text, add_special_tokens=False)
            outs.append(SimpleNamespace(prompt_token_ids=prompt_ids,
                                        outputs=[SimpleNamespace(text=text, token_ids=ids, finish_reason=finish)]))
        return outs


def make_llm(tok, **kw):
    class FakeEngineLLM(QueensLLM):
        def _start_engine(self, **engine_kw):
            self._sampling_params = lambda **p: p
            self.tokenizer = tok
            self.llm = FakeVLLM(tok)

    return FakeEngineLLM("fake", **kw)


def test_force_answer_closes_think_with_one_token(qwen_tokenizer):
    ids = qwen_tokenizer.encode(FORCE_ANSWER, add_special_tokens=False)
    assert qwen_tokenizer.convert_tokens_to_ids("</think>") in ids
    assert qwen_tokenizer.decode(ids) == FORCE_ANSWER


def test_budget_forcing(qwen_tokenizer):
    llm = make_llm(qwen_tokenizer, enable_thinking=True, max_tokens=100, answer_tokens=50)
    r = llm.propose(4, [None, None, None], seeds=[0, 1, 2])
    assert len(llm.llm.calls) == 2
    prompts2, params2 = llm.llm.calls[1]
    assert len(prompts2) == 2 and [p["max_tokens"] for p in params2] == [50, 50]
    assert [p["seed"] for p in params2] == [1 + SEED_OFFSET_ANSWER, 2 + SEED_OFFSET_ANSWER]
    assert [p["max_tokens"] for p in llm.llm.calls[0][1]] == [100, 100, 100]

    assert (r[0].forced, r[0].continued, r[0].board, r[0].finish_reason) == (False, False, (2, 4, 1, 3), "stop")
    assert r[1].forced and not r[1].continued and r[1].board == (3, 1, 4, 2) and r[1].finish_reason == "stop"
    assert r[1].text == "<think>\nstill going" + FORCE_ANSWER + "[3, 1, 4, 2]"
    assert r[2].continued and not r[2].forced and r[2].board == (3, 1, 4, 2)
    assert r[2].text == "<think>\nok\n</think>\n\n[3, 1, 4, 2]"
    force_len = len(qwen_tokenizer.encode(FORCE_ANSWER, add_special_tokens=False))
    tok = lambda t: len(qwen_tokenizer.encode(t, add_special_tokens=False))  # noqa: E731
    assert r[1].n_tokens == tok(FIRST[1][0]) + force_len + tok("[3, 1, 4, 2]")


def test_no_forcing_when_off_or_not_thinking(qwen_tokenizer):
    llm = make_llm(qwen_tokenizer, enable_thinking=True, answer_tokens=0)
    r = llm.propose(4, [None, None, None], seeds=[0, 1, 2])
    assert len(llm.llm.calls) == 1
    assert [x.board for x in r] == [(2, 4, 1, 3), None, None] and not any(x.forced or x.continued for x in r)

    llm = make_llm(qwen_tokenizer, enable_thinking=False, answer_tokens=50)
    llm.propose(4, [None, None, None], seeds=[0, 1, 2])
    assert len(llm.llm.calls) == 1                         # thinking off: a cut-off reply is not extended


def test_mixed_n_and_examples(qwen_tokenizer):
    llm = make_llm(qwen_tokenizer, enable_thinking=True, answer_tokens=50)
    llm.propose([4, 5], [(2, 4, 1, 3), None], seeds=[0, 3])
    first = llm.llm.calls[0][0]
    assert "Here is a board: [2, 4, 1, 3]." in first[0] and "4x4" in first[0] and "5x5" in first[1]


def test_complete_caps_max_tokens_to_fit(qwen_tokenizer):
    from nqueens.llm import render_prompt

    llm = make_llm(qwen_tokenizer, enable_thinking=True, max_tokens=100, answer_tokens=50, max_model_len=400)
    msgs = ["Solve 4-queens.", "x " * 250]
    c = llm.complete(msgs, seeds=[0, 3])
    plen = [len(qwen_tokenizer.encode(render_prompt(qwen_tokenizer, m, True), add_special_tokens=False))
            for m in msgs]
    force = len(qwen_tokenizer.encode(FORCE_ANSWER, add_special_tokens=False))
    room = 400 - plen[1] - 50 - force                     # prompt + reply + FORCE_ANSWER + answer must fit
    assert 0 < room < 100
    assert [p["max_tokens"] for p in llm.llm.calls[0][1]] == [100, room]
    assert [x.max_tokens for x in c] == [100, room] and [x.prompt_tokens for x in c] == plen
    assert c[0].text == FIRST[0][0] and not c[0].forced

    with pytest.raises(ValueError, match="no room"):
        llm.complete(["x " * 400], seeds=[0])
