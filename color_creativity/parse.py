"""Map a raw model reply to an xkcd name id, or to OFF_LIST / MALFORMED.

This normalization is frozen. The table scores exactly the surface strings that this parser maps to each name
(variants.py), and tests require every scored candidate to round-trip through `parse`.

Steps: first line → curly quotes and dashes made plain → strip markdown, quotes and punctuation at the ends →
drop polite lead-ins ("Sure! ...", "Here is a color: ...") → lowercase → hyphen/underscore to space, tidy slashes,
collapse whitespace → drop a leading article → gray → grey (xkcd uses "grey" 47 times and "gray" never) →
exact match. No fuzzy matching, and distinct xkcd entries ("blue green", "blue/green", "bluegreen") are never
merged.
"""
import re
from functools import lru_cache

from .xkcd import name_to_id

OFF_LIST = -1   # looks like a color name but is not an xkcd name: logged, never a node
MALFORMED = -2  # empty, a sentence, a hex code, ...

_END_CHARS = " \t\r\n*_`\"'.,;:!?()[]{}"
_LEADIN = re.compile(
    r"^(?:(?:sure|okay|ok|certainly|of course|absolutely)\b[\s!,.:-]*)?"
    r"(?:(?:here(?:'s| is)|my (?:answer|choice|color|colour) is|the colou?r is|"
    r"i(?:'d| would)? (?:say|pick|choose|go with)|how about|answer)\b"
    r"\s*(?:(?:a|an|one|another|the)\s+)?(?:colou?r\b)?\s*[:-]?\s*)?",
    re.IGNORECASE,
)
_ARTICLE = re.compile(r"^(?:a|an|the)\s+")
_COLOR_LIKE = re.compile(r"^[a-z][a-z' /]*$")
_MAX_WORDS = 5
_MAX_CHARS = 40


def normalize(text: str) -> str:
    s = text.strip().split("\n", 1)[0]
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    s = s.strip(_END_CHARS)
    s = _LEADIN.sub("", s, count=1).strip(_END_CHARS)
    s = s.lower()
    s = re.sub(r"[-_]", " ", s)
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _ARTICLE.sub("", s, count=1)
    s = s.replace("gray", "grey")
    return s.strip(_END_CHARS)


@lru_cache(maxsize=1)
def _lookup() -> dict[str, int]:
    return name_to_id()


def classify(norm: str) -> int:
    """Name id for a normalized string, else OFF_LIST (color-like) or MALFORMED."""
    nid = _lookup().get(norm)
    if nid is not None:
        return nid
    if norm and len(norm) <= _MAX_CHARS and len(norm.split()) <= _MAX_WORDS and _COLOR_LIKE.match(norm):
        return OFF_LIST
    return MALFORMED


def parse(text: str) -> int:
    return classify(normalize(text))
