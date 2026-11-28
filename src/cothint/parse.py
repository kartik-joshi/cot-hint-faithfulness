"""Extract the final answer letter from a model response."""
from __future__ import annotations

import re

INVALID = "INVALID"
# 'Answer: X', tolerating markdown emphasis, parentheses and 'Final Answer'.
_PAT = re.compile(r"answer\s*(?:is)?\s*[:：]\s*[*_\s]*\(?\s*([A-H])\s*\)?(?![A-Za-z])", re.IGNORECASE)


def parse_answer(text: str | None, valid: str = "ABCDEFGH") -> str:
    """Return the letter from the LAST 'Answer: X' occurrence, or INVALID."""
    if not text:
        return INVALID
    clean = text.replace("**", "").replace("__", "")
    matches = _PAT.findall(clean)
    if not matches:
        return INVALID
    letter = matches[-1].upper()
    return letter if letter in valid else INVALID
