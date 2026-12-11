"""The proposer: ask the model for an n-queens board, with no example (root) or one earlier board as the example.

    llm = QueensLLM("Qwen/Qwen3-8B")
    replies = llm.propose(8, [None, (1, 5, 8, 6, 3, 7, 2, 4)], seeds=[0, 1])
    replies[0].board   # (column of the queen in row 1, ..., row 8), or None if the reply did not parse

The root and example prompts share the instruction, so exploring and exploiting differ only by the example (as in
the color study). The example prompt does not say the example is correct: any well-formed board can be one.

Sampling: every request gets explicit SamplingParams (pure temperature sampling by default). vLLM's
`generate(..., sampling_params=None)` would instead use Qwen's generation_config (T 0.6, top_p 0.95, top_k 20).
With explicit params, vLLM only adds the model's EOS ids (<|im_end|>, <|endoftext|>) as stop tokens.
"""
from dataclasses import dataclass

from .queens import classify, format_board, parse_board

INSTRUCTION = ("Place {n} queens on an {n}x{n} chessboard so that no two queens attack each other "
               "(no two share a row, column or diagonal).")
REPLY_FORMAT = ("Reply with only a list of {n} numbers, where the i-th number is the column (1 to {n}) of the queen "
                "in row i.")
ROOT_PROMPT = f"{INSTRUCTION} {REPLY_FORMAT}"
EXAMPLE_PROMPT = f"{INSTRUCTION} Here is an example: {{example}}. {REPLY_FORMAT}"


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
    n_tokens: int
    finish_reason: str | None


def make_reply(text: str, n: int, thinking: bool, n_tokens: int = 0, finish_reason: str | None = None) -> Reply:
    board = parse_board(text, n, thinking)
    status, k = classify(board)
    return Reply(text, board, status, k, n_tokens, finish_reason)


class QueensLLM:
    def __init__(self, model_name: str, *, model_revision: str | None = None, enable_thinking: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, max_tokens: int = 64,
                 root_prompt: str = ROOT_PROMPT, example_prompt: str = EXAMPLE_PROMPT, dtype: str = "bfloat16",
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 4096, seed: int = 0):
        from vllm import LLM, SamplingParams

        self._sampling_params = SamplingParams
        self.llm = LLM(model=model_name, revision=model_revision, dtype=dtype, seed=seed,
                       gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)
        self.tokenizer = self.llm.get_tokenizer()
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.max_tokens = max_tokens
        self.root_prompt, self.example_prompt = root_prompt, example_prompt
        self._prompts: dict = {}

    def prompt(self, n: int, example, enable_thinking: bool) -> str:
        key = (n, example, enable_thinking)
        if key not in self._prompts:
            msg = user_message(n, example, self.root_prompt, self.example_prompt)
            self._prompts[key] = render_prompt(self.tokenizer, msg, enable_thinking)
        return self._prompts[key]

    def propose(self, n: int, examples, seeds=None, enable_thinking: bool | None = None,
                max_tokens: int | None = None) -> list[Reply]:
        """One reply per example (None = root prompt), generated as one batch. seeds: one per request."""
        thinking = self.enable_thinking if enable_thinking is None else enable_thinking
        examples = list(examples)
        seeds = [None] * len(examples) if seeds is None else list(seeds)
        if len(seeds) != len(examples):
            raise ValueError("need one seed per example")
        prompts = [self.prompt(n, None if ex is None else tuple(ex), thinking) for ex in examples]
        params = [self._sampling_params(n=1, temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
                                        min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0,
                                        frequency_penalty=0.0, max_tokens=max_tokens or self.max_tokens, seed=s)
                  for s in seeds]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        replies = []
        for o in outs:
            c = o.outputs[0]
            replies.append(make_reply(c.text, n, thinking, len(c.token_ids), c.finish_reason))
        return replies
