"""One search of the web, through OpenRouter.

OpenRouter does not sell a search alone: a model has to make it. So the bot pays a very
cheap one, the helper, to search once for the words that it gets. The bot ignores what
the helper writes. It takes the results from the list that OpenRouter adds to the
answer, and quotes them itself, so the models that forecast never read a page that is
not a quote.

This tool of OpenRouter is in beta. If it fails or changes, the bot goes on without it.
Problems are fixed phrases, because run logs are public.
"""

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from red_bot.models import Budget, Model, ask, bytes_of
from red_bot.quotes import is_link, one_line
from red_bot.rules import CLOSED_SITES, is_closed

OWN = "metaculus.com"  # what it says about the question is already in the prompt

MOST_RESULTS = 5  # of one search. The price includes ten
MOST_BYTES = 3_600  # of the results of one search, in a prompt
LONGEST_WORDS = 200  # characters of a search
LONGEST_TITLE, LONGEST_SITE, LONGEST_TEXT = 150, 60, 600  # characters of a result
LONGEST_LINK = 300  # so that the ones of three models fit in a comment
EXCERPT = 700  # characters of each page that the tool gives. The bot uses a few less

PATIENCE = 60  # seconds for one search, with all its tries
ROUNDS = 2  # the helper reads and writes twice: to search, and to end its answer
# The most tokens that the results add to what the helper reads. A character has at most
# four bytes, and each result also has a title and an address.
RESULTS = MOST_RESULTS * 4 * (EXCERPT + 1_000)

NOTHING = "nothing new to read"

ASK = """\
Search the web once, with exactly the words below. Then write the address of each result, \
one per line, and nothing else.

{words}
"""


@dataclass(frozen=True)
class Result:
    title: str
    site: str
    text: str  # the parts of the page that have to do with the search
    url: str


@dataclass(frozen=True)
class Look:
    """One search. Without a problem, but with no results, it gave nothing new."""

    words: str
    results: tuple[Result, ...] = ()
    cost: float = 0.0  # in dollars
    problem: str | None = None
    empty: bool = False  # there was nothing at all, not even pages that it already read


class WebSearch:
    def __init__(self, helper: Model):
        tool = {
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "exa",  # it gives its results also to the bot
                "max_results": MOST_RESULTS,
                "max_total_results": MOST_RESULTS,
                "max_uses": 1,
                "max_characters": EXCERPT,
                "excluded_domains": [*CLOSED_SITES, OWN],
            },
        }
        once = {
            "tools": [tool],
            "tool_choice": "required",
            "max_tool_calls": 1,
            "max_tokens": helper.tokens // ROUNDS,
        }
        self._helper = replace(helper, options={**helper.options, **once})
        self.most = self._helper.most(_size("x" * 4 * LONGEST_WORDS))  # dollars

    def search(self, words: str, budget: Budget, known: Collection[str] = ()) -> Look:
        """The best results, without the pages in `known`, that the model already read."""
        words = one_line(words, LONGEST_WORDS, end="")
        prompt = ASK.format(words=words)
        reply = ask(self._helper, prompt, budget, PATIENCE, _size(words))
        found = [result for link in reply.links if (result := _result(link))]
        if not found and reply.problem is not None:
            return Look(words, cost=reply.cost, problem=reply.problem)
        return Look(words, tuple(_best(found, known)), reply.cost, empty=not found)


def _size(words: str) -> int:
    """The most tokens that the helper can read."""
    return ROUNDS * (bytes_of(ASK) + bytes_of(words)) + RESULTS


def _result(link: Any) -> Result | None:
    """One result, or None if it lacks something or the bot cannot use its site."""
    cited = link.get("url_citation") if isinstance(link, dict) else None
    if not isinstance(cited, dict) or not is_link(cited.get("url"), LONGEST_LINK):
        return None
    try:
        host = (urlsplit(cited["url"]).hostname or "").rstrip(".")
    except ValueError:  # it is not an address
        return None
    text = one_line(cited.get("content"), LONGEST_TEXT)
    own = f".{host}".endswith(f".{OWN}")
    if not (host and text) or own or is_closed(host):
        return None
    site = one_line(re.sub(r"^www\.", "", host), LONGEST_SITE)
    title = one_line(cited.get("title"), LONGEST_TITLE)
    return Result(title or site, site, text, cited["url"])


def _best(found: Sequence[Result], known: Collection[str]) -> list[Result]:
    """The first results, each page once, in some bytes at most."""
    chosen: dict[str, Result] = {}
    left = MOST_BYTES
    for result in found:
        size = bytes_of(quote(result)) + len("\n>\n")
        if result.url not in known and result.url not in chosen and size <= left:
            chosen[result.url] = result
            left -= size
    return list(chosen.values())[:MOST_RESULTS]


def quote(result: Result) -> str:
    """Every line starts with ">", so a page cannot pass for the rest of the prompt."""
    return f"> {result.title} | {result.site}\n> {result.text}"


def tell(looks: Sequence[Look]) -> str:
    """The searches of one model, for its next prompt. Each one goes after the others,
    so the text of a prompt is always the start of the next one."""
    return "\n\n".join(_tell(n, look) for n, look in enumerate(looks, 1))


def _tell(number: int, look: Look) -> str:
    if not look.results:
        return f'Search {number}, for "{look.words}", gave {NOTHING}.'
    quotes = "\n>\n".join(map(quote, look.results))
    return f'Search {number}, for "{look.words}":\n\n{quotes}'
