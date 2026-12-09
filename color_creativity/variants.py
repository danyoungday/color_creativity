"""Surface forms of each xkcd name that the table scores.

The table needs P(reply parses to name). A reply is a token sequence ending in the end-of-turn token, so we sum the
probabilities of the likely surface strings that `parse` maps to the name: case pattern × hyphen-or-space ×
gray-or-grey × optional trailing "." × optional **bold**. Validation (table.py) measures how much of the model's
real output these strings cover.
"""
import re

CASES = ("lower", "sentence", "title", "upper")
_TITLE = re.compile(r"(^|[\s/-])([a-z])")


def apply_case(s: str, case: str) -> str:
    if case == "lower":
        return s.lower()
    if case == "upper":
        return s.upper()
    if case == "sentence":
        return s[:1].upper() + s[1:]
    if case == "title":
        return _TITLE.sub(lambda m: m.group(1) + m.group(2).upper(), s)
    raise ValueError(f"unknown case pattern {case!r}")


def surface_variants(name: str, cases=CASES, hyphen: bool = True, gray: bool = True,
                     trailing=("", "."), bold: bool = False) -> list[str]:
    """Distinct surface strings for an xkcd name (all map back to `name` under parse.parse)."""
    bases = {name}
    if gray and "grey" in name:
        bases.add(name.replace("grey", "gray"))
    if hyphen and " " in name:
        bases |= {b.replace(" ", "-") for b in list(bases)}
    cased = {apply_case(b, c) for b in bases for c in cases}
    wrappers = ("", "**") if bold else ("",)
    out = {f"{w}{s}{w}{p}" for s in cased for p in trailing for w in wrappers}
    return sorted(out)


def build_candidates(names, spec: dict) -> tuple[list[int], list[str]]:
    """Flatten all names' variants into (name_id, text) lists, grouped contiguously by name id."""
    name_ids, texts = [], []
    for nid, name in enumerate(names):
        for v in surface_variants(
            name,
            cases=tuple(spec.get("variant_cases", CASES)),
            hyphen=bool(spec.get("variant_hyphen", True)),
            gray=bool(spec.get("variant_gray", True)),
            trailing=tuple(spec.get("variant_trailing", ("", "."))),
            bold=bool(spec.get("variant_bold", False)),
        ):
            name_ids.append(nid)
            texts.append(v)
    return name_ids, texts
