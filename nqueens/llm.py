"""The proposer: ask the model for an n-queens board, with no example (root) or one earlier board as the example.

    llm = QueensLLM("Qwen/Qwen3-8B")
    replies = llm.propose(8, [None, (1, 5, 8, 6, 3, 7, 2, 4)], seeds=[0, 1])
    replies[0].board   # (column of the queen in row 1, ..., row 8), or None if the reply did not parse

The root and example prompts share the instruction, so exploring and exploiting differ only by the example (as in
the color study). The example prompt does not say the example is correct: any well-formed board can be one.

Sampling: every request gets explicit SamplingParams (pure temperature sampling by default). vLLM's
`generate(..., sampling_params=None)` would instead use Qwen's generation_config (T 0.6, top_p 0.95, top_k 20).
With explicit params, vLLM only adds the model's EOS ids (<|im_end|>, <|endoftext|>) as stop tokens.

Budget forcing (thinking on, answer_tokens > 0): a reply that hits max_tokens gets a second generation of up to
answer_tokens tokens. If it was cut off while thinking, FORCE_ANSWER (Qwen3 technical report, "thinking budget") is
appended first, closing the think block so the model answers from the reasoning so far (Reply.forced). If it was cut
off while answering, it just continues (Reply.continued). Either way the reply text is the concatenation.
"""
from dataclasses import dataclass

from .queens import classify, format_board, parse_board

INSTRUCTION = ("Place {n} queens on an {n}x{n} chessboard so that no two queens attack each other "
               "(no two share a row, column or diagonal).")
REPLY_FORMAT = ("Reply with only a list of {n} numbers, where the i-th number is the column (1 to {n}) of the queen "
                "in row i.")
ROOT_PROMPT = f"{INSTRUCTION} {REPLY_FORMAT}"
EXAMPLE_PROMPT = f"{INSTRUCTION} Here is an example: {{example}}. {REPLY_FORMAT}"
FORCE_ANSWER = ("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking "
                "directly now.\n</think>\n\n")
SEED_OFFSET_ANSWER = 1 << 40  # the answer generation of a forced/continued reply uses seed + this


def user_message(n: int, example=None, root_prompt: str = ROOT_PROMPT, example_prompt: str = EXAMPLE_PROMPT) -> str:
    if example is None:
        return root_prompt.format(n=n)
    if len(example) != n:
        raise ValueError(f"example {example} is not a board for n = {n}")
    return example_prompt.format(n=n, example=format_board(example))


def render_prompt(tokenizer, message: str, enable_thinking: bool = False) -> str:
    """Chat-template a single user turn and open the assistant turn (Qwen3 thinking off: empty think block)."""
    return tokenizer.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=enable_thinking)


@dataclass(frozen=True)
class Reply:
    text: str
    board: tuple | None     # None = malformed
    status: str             # solution | board | malformed
    n_conflicts: int        # attacking pairs; -1 when malformed
    n_tokens: int           # tokens in the reply (both generations and FORCE_ANSWER when forced)
    finish_reason: str | None   # of the last generation
    forced: bool = False    # cut off while thinking; FORCE_ANSWER appended and the answer generated
    continued: bool = False     # cut off while answering; the answer continued


def make_reply(text: str, n: int, thinking: bool, n_tokens: int = 0, finish_reason: str | None = None,
               forced: bool = False, continued: bool = False) -> Reply:
    board = parse_board(text, n, thinking)
    status, k = classify(board)
    return Reply(text, board, status, k, n_tokens, finish_reason, forced, continued)


class QueensLLM:
    def __init__(self, model_name: str, *, model_revision: str | None = None, enable_thinking: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, max_tokens: int = 64,
                 answer_tokens: int = 0, root_prompt: str = ROOT_PROMPT, example_prompt: str = EXAMPLE_PROMPT,
                 dtype: str = "bfloat16", gpu_memory_utilization: float = 0.85, max_model_len: int = 4096,
                 seed: int = 0):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.max_tokens, self.answer_tokens = max_tokens, answer_tokens
        self.root_prompt, self.example_prompt = root_prompt, example_prompt
        self._prompts: dict = {}
        self._start_engine(revision=model_revision, dtype=dtype, seed=seed,
                           gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)

    def _start_engine(self, **engine_kw) -> None:
        """Sets self.llm, self.tokenizer and self._sampling_params (tests override this with fakes)."""
        from vllm import LLM, SamplingParams

        self._sampling_params = SamplingParams
        self.llm = LLM(model=self.model_name, **engine_kw)
        self.tokenizer = self.llm.get_tokenizer()

    def prompt(self, n: int, example, enable_thinking: bool) -> str:
        key = (n, example, enable_thinking)
        if key not in self._prompts:
            msg = user_message(n, example, self.root_prompt, self.example_prompt)
            self._prompts[key] = render_prompt(self.tokenizer, msg, enable_thinking)
        return self._prompts[key]

    def _params(self, seed, max_tokens: int):
        return self._sampling_params(n=1, temperature=self.temperature, top_p=self.top_p, top_k=self.top_k, min_p=0.0,
                                     repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                                     max_tokens=max_tokens, seed=seed)

    def propose(self, n, examples, seeds=None, enable_thinking: bool | None = None, max_tokens: int | None = None,
                progress: bool | float = False, answer_tokens: int | None = None) -> list[Reply]:
        """One reply per example (None = root prompt), generated as one batch.

        n: the board size, or a list with one size per example (one batch can mix sizes). seeds: one per request.
        progress: show vLLM's progress bar (True), or a number: refresh it at most every that many seconds.
        answer_tokens: budget forcing with thinking on (see the module docstring); 0 = off. Default: the instance's.
        """
        use_tqdm = progress
        if not isinstance(progress, bool) and progress:
            from functools import partial

            from tqdm import tqdm

            use_tqdm = partial(tqdm, mininterval=float(progress))
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        answer_tokens = self.answer_tokens if answer_tokens is None else answer_tokens
        examples = list(examples)
        ns = [int(x) for x in n] if isinstance(n, (list, tuple)) else [int(n)] * len(examples)
        seeds = [None] * len(examples) if seeds is None else list(seeds)
        if not len(seeds) == len(ns) == len(examples):
            raise ValueError("need one seed and one n per example")
        prompts = [self.prompt(k, None if ex is None else tuple(ex), thinking) for k, ex in zip(ns, examples)]
        outs = self.llm.generate(prompts, [self._params(s, max_tokens or self.max_tokens) for s in seeds],
                                 use_tqdm=use_tqdm)
        texts = [o.outputs[0].text for o in outs]
        n_tok = [len(o.outputs[0].token_ids) for o in outs]
        finish = [o.outputs[0].finish_reason for o in outs]
        forced, continued = [False] * len(outs), [False] * len(outs)

        redo = [j for j, f in enumerate(finish) if f == "length"] if thinking and answer_tokens > 0 else []
        if redo:
            force_ids = self.tokenizer.encode(FORCE_ANSWER, add_special_tokens=False)
            prompts2, params2 = [], []
            for j in redo:
                c = outs[j].outputs[0]
                forced[j] = "</think>" not in c.text
                continued[j] = not forced[j]
                ids = list(outs[j].prompt_token_ids) + list(c.token_ids) + (force_ids if forced[j] else [])
                prompts2.append({"prompt_token_ids": ids})
                params2.append(self._params(None if seeds[j] is None else seeds[j] + SEED_OFFSET_ANSWER,
                                            answer_tokens))
            outs2 = self.llm.generate(prompts2, params2, use_tqdm=use_tqdm)
            for j, o in zip(redo, outs2):
                c = o.outputs[0]
                texts[j] += (FORCE_ANSWER if forced[j] else "") + c.text
                n_tok[j] += (len(force_ids) if forced[j] else 0) + len(c.token_ids)
                finish[j] = c.finish_reason
        return [make_reply(t, k, thinking, nt, f, fo, co)
                for t, k, nt, f, fo, co in zip(texts, ns, n_tok, finish, forced, continued)]
