"""The run by hand over closed questions. It must work without any key."""

import re

import pytest

import read_sources
from red_bot import web
from red_bot.research import Study
from red_bot.web import Page, Unread


class SomePages:
    """Only one site answers."""

    def read(self, url: str) -> Page:
        if "wikipedia.org" in url:
            return Page(url, "text/html", "<p>Some words about the index.</p>" * 20)
        raise Unread(web.ROBOTS)


@pytest.fixture
def summary(monkeypatch, tmp_path):
    for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "ASKNEWS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(file))
    return file


def test_says_what_it_could_read(monkeypatch, summary, capsys):
    monkeypatch.setattr(read_sources, "Web", SomePages)
    assert read_sources.main() == 0
    out, text = capsys.readouterr().out, summary.read_text()
    assert text in out
    assert text.startswith("## Sources of closed questions\n\nPages: ")
    pages = int(re.search(r"Pages: (\d+), cited by 82 questions\n", text)[1])
    read = int(re.search(r"\n- (\d+): read\n", text)[1])
    refused = int(re.search(rf"\n- (\d+): {re.escape(web.ROBOTS)}\n", text)[1])
    assert pages == read + refused and 0 < read < refused
    assert re.search(r"Questions with a text for the models: [1-9] of 82\n", text)
    assert "Questions about a number: 23\n" in text


def test_says_that_it_does_not_replace_the_goal(monkeypatch, summary):
    monkeypatch.setattr(read_sources, "Web", SomePages)
    read_sources.main()
    last = summary.read_text().splitlines()[-1]
    assert last == read_sources.WARNING
    assert "does not replace the goal" in last and "no wrong series" in last


def test_it_is_an_error_if_nothing_can_be_read(monkeypatch, summary):
    def fails(self, url: str) -> Page:
        raise Unread(web.NO_CONNECTION)

    monkeypatch.setattr(SomePages, "read", fails)
    monkeypatch.setattr(read_sources, "Web", SomePages)
    assert read_sources.main() == 1


def test_the_series_end_when_each_question_opened(monkeypatch, summary):
    seen = {}

    def look(question, _, today):
        seen[question.id_of_post] = (question.open_time.date(), today)
        return Study(notes=("", ""))

    monkeypatch.setattr(read_sources, "study", look)
    read_sources.main()
    assert len(seen) == 82
    assert all(opened == today for opened, today in seen.values())
