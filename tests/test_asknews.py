"""One search on a simulated AskNews: what the bot asks, what it reads and what fails."""

import gzip
import json
import time
from datetime import date

import pytest
from asknews_sdk.dto.news import SearchResponse
from fake_models import hangs_up, never_ends, never_starts, sends
from fake_news import KEY, article, finds, refuses

from red_bot import asknews
from red_bot.asknews import (
    ARCHIVE,
    CREDITS,
    LONGEST_LINK,
    LONGEST_TEXT,
    LONGEST_TITLE,
    LONGEST_WORDS,
    NO_CONNECTION,
    RECENT,
    REFUSED,
    UNREADABLE,
    Article,
    AskNews,
    NoNews,
)


@pytest.fixture
def ask(newsroom):
    return AskNews(KEY, newsroom.url, pace=0)


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The pauses that the bot makes. The clock moves, and nobody waits."""
    made, start = [], time.monotonic()

    def sleep(seconds: float) -> None:
        made.append(seconds)

    monkeypatch.setattr("red_bot.asknews.time.sleep", sleep)
    now = lambda: start + sum(made)  # noqa: E731
    monkeypatch.setattr("red_bot.asknews.time.monotonic", now)
    return made


# ------------------------------------------------------------------ a normal search


def test_a_search(ask, newsroom):
    newsroom.next = [finds(article(1), article(2, "2026-12-01"))]
    first, second = ask.search("Will it rain?", RECENT)
    assert first == Article(
        date(2026, 12, 25),
        "The Example",
        "Title 1",
        "First point of 1. Second point.",
        "https://news.example/1",
    )
    assert second.day == date(2026, 12, 1)


@pytest.mark.parametrize("hours, credits", [(RECENT, 1), (ARCHIVE, 5)])
def test_what_it_asks_and_what_it_costs(ask, newsroom, hours, credits):
    ask.search("Will it rain & snow?", hours)
    assert newsroom.asked == [
        {
            "query": "Will it rain & snow?",
            "hours_back": str(hours),
            "method": "both",
            "n_articles": "10",
            "return_type": "dicts",
            "try_cache": "1h",
        }
    ]
    assert newsroom.keys == [f"Bearer {KEY}"]
    assert ask.credits == credits


def test_the_agreed_limits():
    """Two days cost one credit, and the archive has at most 160 days."""
    assert (RECENT, ARCHIVE) == (48, 150 * 24)
    assert CREDITS == {RECENT: 1, ARCHIVE: 5}
    assert (asknews.URL, asknews.KEY) == ("https://api.asknews.app", "ASKNEWS_API_KEY")
    assert asknews.PACE > 2 and asknews.MOST_ARTICLES == 10


@pytest.mark.parametrize(
    "usage, credits", [({"credits": 0}, 0), ({}, 5), (None, 5), ({"credits": None}, 5)]
)
def test_the_credits_that_it_says(ask, newsroom, usage, credits):
    newsroom.next = [finds(article(1), usage=usage)]
    ask.search("rain", ARCHIVE)
    assert ask.credits == credits


def test_the_simulated_service_speaks_the_official_format(newsroom):
    import requests

    for hours in (RECENT, ARCHIVE):
        AskNews(KEY, newsroom.url, pace=0).search("rain", hours)
    asked = newsroom.asked[-1]
    headers = {"Authorization": f"Bearer {KEY}"}
    where = f"{newsroom.url}/v1/news/search"
    body = requests.get(where, params=asked, headers=headers).json()
    read = SearchResponse.model_validate(body)
    assert len(read.as_dicts) == 2 and read.usage.credits == 5


def test_a_long_search_is_cut_in_a_word(ask, newsroom):
    ask.search("one\ntwo " * 100, RECENT)
    (words,) = newsroom.words()
    assert LONGEST_WORDS - 9 < len(words) <= LONGEST_WORDS
    assert set(words.split()) == {"one", "two"}


def test_nothing_found(ask, newsroom):
    for nothing in (finds(as_dicts=[]), finds(as_dicts=None), refuses(404)):
        newsroom.next = [nothing]
        assert ask.search("rain", RECENT) == []
    assert len(newsroom.asked) == 3


# ---------------------------------------------------------------------- the articles


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"key_points": None}, "Summary 1."),
        ({"key_points": []}, "Summary 1."),
        ({"key_points": "One text."}, "One text."),
        ({"key_points": ["a\nb", "c\u2028d\x85e\x0bf"]}, "a b c d e f"),
    ],
)
def test_what_an_article_says(ask, newsroom, extra, expected):
    newsroom.next = [finds(article(1, **extra))]
    (found,) = ask.search("rain", RECENT)
    assert found.text == expected


def test_names_that_can_be_missing(ask, newsroom):
    newsroom.next = [finds(article(1, eng_title="", source_id=None))]
    (found,) = ask.search("rain", RECENT)
    assert (found.title, found.source) == ("Título 1", "news.example")


def test_long_texts_are_cut_in_a_word(ask, newsroom):
    newsroom.next = [finds(article(1, eng_title="ab " * 99, key_points=["cd " * 999]))]
    (found,) = ask.search("rain", RECENT)
    assert LONGEST_TITLE - 9 < len(found.title) <= LONGEST_TITLE
    assert LONGEST_TEXT - 9 < len(found.text) <= LONGEST_TEXT
    assert found.title.endswith("ab [...]") and found.text.endswith("cd [...]")


@pytest.mark.parametrize(
    "extra",
    [
        {"pub_date": None},
        {"pub_date": "yesterday"},
        {"eng_title": None, "title": " "},
        {"key_points": None, "summary": ""},
        {"article_url": None},
        {"article_url": "ftp://news.example/1"},
        {"article_url": "https://news.example/a b"},
        {"article_url": "https://news.example/>x"},
        {"article_url": "https://news.example/" + "a" * LONGEST_LINK},
    ],
)
def test_an_article_without_something_is_left_out(ask, newsroom, extra):
    newsroom.next = [finds(article(1, **extra), "no article", article(2))]
    (found,) = ask.search("rain", RECENT)
    assert found.title == "Title 2"


def test_the_day_is_the_one_of_utc(ask, newsroom):
    newsroom.next = [finds(article(1, pub_date="2026-12-25T23:30:00-06:00"))]
    (found,) = ask.search("rain", RECENT)
    assert found.day == date(2026, 12, 26)


# ------------------------------------------------------------------------- failures


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 529])
def test_an_error_that_may_pass_gets_two_more_tries(ask, newsroom, waits, status):
    newsroom.next = [refuses(status)] * 2
    assert len(ask.search("rain", RECENT)) == 2
    newsroom.next = [refuses(status)] * 9
    with pytest.raises(NoNews, match=REFUSED.format(status=status)):
        ask.search("rain", RECENT)
    assert len(newsroom.asked) == 6
    assert waits == [0, 5, 15] * 2


@pytest.mark.parametrize("status", [302, 400, 401, 402, 403, 422])
def test_any_other_error_is_final(ask, newsroom, waits, status):
    newsroom.next = [refuses(status, Location="http://127.0.0.1:1/")]
    with pytest.raises(NoNews) as failed:
        ask.search("rain", RECENT)
    assert str(failed.value) == f"AskNews refused with error {status}"
    assert len(newsroom.asked) == 1 and ask.credits == 0


@pytest.mark.parametrize("header, wait", [("12", 12), ("1", 5), ("soon", 5)])
def test_it_waits_what_the_service_asks(ask, newsroom, waits, header, wait):
    newsroom.next = [refuses(429, Retry_After=header)]
    ask.search("rain", RECENT)
    assert waits == [0, wait]


def test_it_does_not_wait_longer_than_its_patience(ask, newsroom, waits):
    newsroom.next = [refuses(429, Retry_After="61")]
    with pytest.raises(NoNews, match="429"):
        ask.search("rain", RECENT)
    assert len(newsroom.asked) == 1


def test_searches_keep_their_distance(newsroom, waits):
    service = AskNews(KEY, newsroom.url)
    for _ in range(3):
        service.search("rain", RECENT)
    assert waits == pytest.approx([0, asknews.PACE, asknews.PACE])


def test_a_lost_connection_is_tried_again(ask, newsroom, waits):
    newsroom.next = [hangs_up, hangs_up]
    assert len(ask.search("rain", RECENT)) == 2
    newsroom.next = [hangs_up] * 3
    with pytest.raises(NoNews, match=NO_CONNECTION):
        ask.search("rain", RECENT)


def test_an_answer_that_ends_too_soon_is_asked_again(ask, newsroom, waits):
    def cuts(handler, _):
        handler.send_response(200)
        handler.send_header("Content-Length", "1000")
        handler.end_headers()
        handler.wfile.write(b'{"as_dicts": []}')
        handler.close_connection = True

    newsroom.next = [cuts]
    assert len(ask.search("rain", RECENT)) == 2
    assert len(newsroom.asked) == 2


@pytest.mark.parametrize("stuck", [never_ends, never_starts])
def test_an_answer_that_does_not_come_is_abandoned(ask, newsroom, monkeypatch, stuck):
    monkeypatch.setattr(asknews, "PATIENCE", 0.5)
    newsroom.next = [stuck]
    start = time.monotonic()
    with pytest.raises(NoNews, match=NO_CONNECTION):
        ask.search("rain", RECENT)
    assert time.monotonic() - start < 5


def test_an_answer_that_is_too_big_is_not_asked_again(ask, newsroom, monkeypatch):
    monkeypatch.setattr(asknews, "MOST_BYTES", 100)
    with pytest.raises(NoNews, match=UNREADABLE):
        ask.search("rain", RECENT)
    assert len(newsroom.asked) == 1


def test_an_answer_that_comes_compressed(ask, newsroom):
    body = gzip.compress(json.dumps({"as_dicts": [article(1)]}).encode())
    newsroom.next = [sends(body, Content_Encoding="gzip")]
    (found,) = ask.search("rain", RECENT)
    assert found.title == "Title 1"


@pytest.mark.parametrize(
    "body",
    [b"", b"<html>", [], "text", {"as_dicts": 5}, {"as_dicts": ["a"]}, {"usage": "a"}],
)
def test_an_answer_in_another_format(ask, newsroom, waits, body):
    newsroom.next = [sends(body)]
    with pytest.raises(NoNews, match=UNREADABLE):
        ask.search("rain", RECENT)
    assert len(newsroom.asked) == 1
