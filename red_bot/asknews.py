"""One search of the news on AskNews, which gives free access to some bots of Metaculus.

Each search costs credits: one for the last two days, five for the older news. When the
credits of the month run out, AskNews refuses with error 402. It only charges money to
an account that somebody filled in advance, and ours stays empty.

Problems are fixed phrases without the words of AskNews, because run logs are public.
"""

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import requests
from urllib3.exceptions import HTTPError

from red_bot.models import PASSING, seconds

URL = "https://api.asknews.app"
KEY = "ASKNEWS_API_KEY"  # the environment variable that holds the key, never the key

RECENT, ARCHIVE = 48, 3_600  # hours back. With more than 48, a search costs 5 credits
CREDITS = {RECENT: 1, ARCHIVE: 5}  # if the answer does not say what it cost
MOST_ARTICLES = 10  # the plan does not allow more

PACE = 2.5  # seconds between searches. The plan allows one every 2
PATIENCE = 60  # seconds for one search, with all its tries
PAUSES = (5, 15)  # seconds before each new try
MOST_BYTES = 5_000_000  # of an answer

LONGEST_WORDS = 300  # characters of a search
LONGEST_SOURCE, LONGEST_TITLE, LONGEST_TEXT = 60, 200, 700  # characters of an article
LONGEST_LINK = 500  # so that twenty of them fit in a comment

NO_CONNECTION = "AskNews did not answer"
REFUSED = "AskNews refused with error {status}"
UNREADABLE = "AskNews sent something else"


class NoNews(Exception):
    """The search failed. The reason is a fixed phrase, safe for a public log."""


@dataclass(frozen=True)
class Article:
    day: date
    source: str
    title: str
    text: str  # what it says, in a few sentences that AskNews wrote
    url: str


class AskNews:
    def __init__(self, key: str, url: str = URL, pace: float = PACE):
        self.credits = 0  # spent in this run
        self._key = key
        self._url = url
        self._pace = pace
        self._last = float("-inf")  # when the last search started

    def search(self, words: str, hours: int) -> list[Article]:
        """The articles of the last hours that have to do with some words, best first."""
        deadline = time.monotonic() + PATIENCE
        asked = {
            "query": _one_line(words, LONGEST_WORDS, end=""),
            "hours_back": hours,
            "method": "both",  # by the words and by the meaning
            "n_articles": MOST_ARTICLES,
            "return_type": "dicts",
            "try_cache": "1h",  # the same search again costs less
        }
        problem, wait = NO_CONNECTION, 0.0
        for pause in (0, *PAUSES):
            pause = max(pause, wait, self._last + self._pace - time.monotonic())
            if time.monotonic() + pause > deadline:
                break
            time.sleep(pause)
            self._last = time.monotonic()
            try:
                status, wait, body = self._get(asked, deadline)
            except (requests.RequestException, HTTPError):
                problem, wait = NO_CONNECTION, 0.0
                continue
            if status == 200:
                return self._read(body, hours)
            if status == 404:  # nothing was found
                return []
            problem = REFUSED.format(status=status)
            if status not in PASSING:
                break
        raise NoNews(problem)

    def _get(
        self, asked: Mapping[str, Any], deadline: float
    ) -> tuple[int, float, bytes]:
        """The status, the seconds that AskNews asks to wait, and the body."""
        with requests.get(
            f"{self._url}/v1/news/search",
            params=asked,
            headers={
                "Authorization": f"Bearer {self._key}",
                "Accept-Encoding": "identity",
            },
            timeout=(10, max(1, deadline - time.monotonic())),
            allow_redirects=False,  # the key goes to this address only
            stream=True,
        ) as response:
            body = bytearray()
            # A slow answer keeps the connection alive, so the clock is checked at
            # every piece that arrives.
            while piece := response.raw.read1(65_536, decode_content=True):
                body += piece
                if len(body) > MOST_BYTES:  # and asking again would cost the same
                    raise NoNews(UNREADABLE)
                if time.monotonic() > deadline:
                    raise requests.Timeout
            wait = seconds(response.headers.get("Retry-After"))
            return response.status_code, wait, bytes(body)

    def _read(self, raw: bytes, hours: int) -> list[Article]:
        try:
            body = json.loads(raw)
            entries = body.get("as_dicts") or []
            cost = (body.get("usage") or {}).get("credits")
            articles = [article for entry in entries if (article := _article(entry))]
        except (ValueError, TypeError, AttributeError):
            raise NoNews(UNREADABLE) from None
        self.credits += cost if isinstance(cost, int) else CREDITS[hours]
        if entries and not articles:
            raise NoNews(UNREADABLE)
        return articles


def _article(entry: Any) -> Article | None:
    """One article, or None if it lacks something that the bot needs."""
    if not isinstance(entry, dict):
        return None
    link = entry.get("article_url")
    try:
        day = datetime.fromisoformat(entry["pub_date"]).astimezone(UTC).date()
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    points = entry.get("key_points") or entry.get("summary")
    if isinstance(points, list):
        points = " ".join(map(str, points))
    title = _one_line(entry.get("eng_title") or entry.get("title"), LONGEST_TITLE)
    text = _one_line(points, LONGEST_TEXT)
    if not (title and text and _is_link(link)):
        return None
    source = entry.get("source_id") or entry.get("domain_url")
    return Article(day, _one_line(source, LONGEST_SOURCE), title, text, link)


def _is_link(link: Any) -> bool:
    """It goes in a comment between < and >, so it cannot have any of them."""
    fits = isinstance(link, str) and len(link) <= LONGEST_LINK
    return fits and bool(re.fullmatch(r"https?://[^\s<>]+", link))


def _one_line(text: Any, most: int, end: str = " [...]") -> str:
    """A text without line breaks of any kind. If it is too long, it loses some words."""
    text = " ".join(str(text or "").split())
    if len(text) <= most:
        return text
    return text[: most - len(end)].rsplit(" ", 1)[0] + end
