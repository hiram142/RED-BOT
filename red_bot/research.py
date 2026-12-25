"""What the bot finds out about a question before it asks the models."""

import re
from html import unescape
from urllib.parse import urlsplit

from forecasting_tools.data_models.questions import MetaculusQuestion

OWN = "metaculus.com"  # the site of the questions needs a key, and is never a source


def links(question: MetaculusQuestion) -> list[str]:
    """The web addresses in the rules of a question, in the order they appear."""
    texts = [question.resolution_criteria, question.fine_print]
    found = [link for text in texts for link in _links(text or "")]
    return [
        link
        for link in dict.fromkeys(found)
        if not f".{urlsplit(link).hostname or OWN}".endswith(f".{OWN}")
    ]


def _links(text: str) -> list[str]:
    text = re.sub(r"\\([\W_])", r"\1", text)  # Markdown writes a_b as a\_b
    found = []
    for start in re.finditer(r"https?://", text):
        rest = re.match(r"[^\s<>\"`]*", text[start.end() :])[0]
        link = start[0] + _until_it_closes(rest)
        found.append(unescape(link).rstrip(".,;:!?*'_"))
    return found


def _until_it_closes(text: str) -> str:
    """An address inside brackets ends where they close, unless they opened in it."""
    open_ = []
    for place, letter in enumerate(text):
        if letter in "([":
            open_.append(letter)
        elif letter in ")]":
            if not open_:
                return text[:place]
            open_.pop()
    return text
