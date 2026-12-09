"""Prompt rows. Row 0 is the root prompt (no example); row i+1 uses xkcd name i as the single example.

The two prompts share the instruction, so the only difference between exploring and exploiting is the example.
"""
from .variants import apply_case

ROOT_PROMPT = "Name a color. Reply with only the color name."
ONE_SHOT_PROMPT = "Name a color. Here is an example: {example}. Reply with only the color name."


def row_user_message(row: int, names, root_prompt: str = ROOT_PROMPT, one_shot_prompt: str = ONE_SHOT_PROMPT,
                     example_case: str = "sentence") -> str:
    if row == 0:
        return root_prompt
    return one_shot_prompt.format(example=apply_case(names[row - 1], example_case))


def render_prompt(tokenizer, user_message: str, enable_thinking: bool = False) -> str:
    """Chat-template a single user turn and open the assistant turn (Qwen3: empty think block when off)."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def render_rows(tokenizer, names, rows, cfg: dict) -> list[str]:
    return [
        render_prompt(
            tokenizer,
            row_user_message(r, names, cfg.get("root_prompt", ROOT_PROMPT), cfg.get("one_shot_prompt", ONE_SHOT_PROMPT),
                             cfg.get("example_case", "sentence")),
            enable_thinking=bool(cfg.get("enable_thinking", False)),
        )
        for r in rows
    ]
