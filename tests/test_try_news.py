"""The check of the real AskNews, here with the simulated one."""

import pytest
from fake_news import KEY, finds, refuses

import try_news


@pytest.fixture
def check(newsroom, monkeypatch):
    monkeypatch.setenv("ASKNEWS_API_KEY", KEY)
    monkeypatch.setattr("red_bot.asknews.time.sleep", lambda _: None)
    return lambda: try_news.main(newsroom.url)


def test_the_two_searches(check, newsroom, capsys):
    assert check() == 0
    assert [asked["hours_back"] for asked in newsroom.asked] == ["48", "3600"]
    said = capsys.readouterr().out
    assert said == (
        "ok    last 48 hours: 2 articles, 1 credits, from 2026-11-30 to 2026-12-25\n"
        "ok    last 3600 hours: 2 articles, 5 credits, from 2026-11-30 to 2026-12-25\n"
    )


@pytest.mark.parametrize(
    "answer, reason",
    [(refuses(402), "AskNews refused with error 402"), (finds(), "0 articles")],
)
def test_a_search_without_articles_is_a_failure(
    check, newsroom, capsys, answer, reason
):
    newsroom.next = [answer]
    assert check() == 1
    said = capsys.readouterr().out
    assert f"FAIL  last 48 hours: {reason}" in said and "ok    last 3600" in said


def test_it_needs_the_key(check, newsroom, monkeypatch, capsys):
    monkeypatch.setenv("ASKNEWS_API_KEY", "")
    assert check() == 2 and newsroom.asked == []
    assert "ASKNEWS_API_KEY is not set" in capsys.readouterr().out
