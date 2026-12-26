"""Texts of others, cleaned so that they cannot pass for the bot's own words.

The bot puts each one in a line that starts with ">". So it needs texts without line
breaks, and links that cannot close the "<" and ">" around them in a comment.
"""

import re
from typing import Any


CONTROL = r"\x00-\x1f\x7f"  # characters that the site or a model could refuse


def one_line(text: Any, most: int, end: str = " [...]") -> str:
    """A text without line breaks of any kind. If it is too long, it loses some words."""
    text = " ".join(re.sub(f"[{CONTROL}]", " ", str(text or "")).split())
    if len(text) <= most:
        return text
    return text[: most - len(end)].rsplit(" ", 1)[0] + end


def is_link(link: Any, longest: int) -> bool:
    fits = isinstance(link, str) and len(link) <= longest
    return fits and bool(re.fullmatch(rf"https?://[^\s<>{CONTROL}]+", link))
