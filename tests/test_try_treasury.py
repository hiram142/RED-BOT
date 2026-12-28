"""The check of the official yields with closed questions, here with an invented file."""

from dataclasses import replace
from datetime import date, timedelta

import pytest
from fake_treasury import number

import try_treasury
from red_bot import treasury
from red_bot.motor import MOST_STEPS, evaluate
from red_bot.web import Web

CLOSED = try_treasury.closed_questions()
WITH = [closed for closed in CLOSED if closed.value]
LAST = date(2026, 12, 24)


@pytest.fixture
def published(official, monkeypatch, tmp_path):
    """The file has the numbers that decided the questions."""
    for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "ASKNEWS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    known = {}
    for closed in WITH:
        (name,) = treasury.named(try_treasury.question_of(closed))
        early = closed.post in try_treasury.OF_THE_DAY_BEFORE
        known[name, closed.day - timedelta(early)] = closed.value
    official.publish(LAST, known)
    return official, known


def test_all_of_them_are_right(published, capsys, tmp_path):
    assert try_treasury.main() == 0
    out, summary = capsys.readouterr().out, (tmp_path / "summary.md").read_text()
    assert summary in out
    assert "- 21: right\n- 0: WRONG\n- 0: missed" in summary
    assert "- 16: no series, as it should be\n" in summary
    assert len(WITH) == 21 and len(CLOSED) == 37


def test_each_question_is_there_once():
    assert len({(closed.post, closed.day) for closed in CLOSED}) == len(CLOSED)
    assert all(closed.day.weekday() < 5 for closed in CLOSED)
    assert try_treasury.OF_THE_DAY_BEFORE == {43905}


@pytest.mark.parametrize("wrong", ["4.01", ""])
def test_a_number_that_is_not_the_one_that_decided_it(published, capsys, wrong):
    official, known = published
    official.publish(LAST, known | {("2 Yr", date(2026, 5, 14)): wrong or "N/A"})
    assert try_treasury.main() == 1
    out = capsys.readouterr().out
    assert "43419  2026-05-14  WRONG\n" in out
    assert "- 20: right\n- 1: WRONG\n" in out


def test_a_day_that_the_file_does_not_have(published):
    """Although the day before has the number that decided the question."""
    official, known = published
    official.publish(LAST, known | {("2 Yr", date(2026, 5, 13)): "4.00"})
    text = Web().read(treasury.FILE.format(year=2026)).text
    (line,) = [line for line in text.splitlines() if line.startswith("05/14/2026")]
    official.give(2026, text.replace(f"{line}\n", ""))
    (closed,) = [closed for closed in WITH if closed.post == 43419]
    assert try_treasury.check(closed, Web()) == try_treasury.WRONG


def test_a_series_where_there_should_be_none(published):
    title = "What will the 10-year Treasury yield be on August 14, 2026?"
    day, web = date(2026, 8, 14), Web()
    for value, expected in (
        (number("10 Yr", day), try_treasury.RIGHT),
        ("9.99", try_treasury.WRONG),
        ("", try_treasury.WRONG),
    ):
        closed = try_treasury.Closed(1, title, "The value of DGS10", day, value)
        assert try_treasury.check(closed, web) == expected


def test_a_series_that_the_bot_misses(published, monkeypatch, capsys):
    monkeypatch.setattr(treasury, "find_series", lambda *_: treasury.NOT_APPROVED)
    assert try_treasury.main() == 1
    assert "- 0: right\n- 0: WRONG\n- 21: missed" in capsys.readouterr().out


def test_a_series_about_another_day(published, monkeypatch, capsys):
    """Its column is the right one, but it is one day early."""
    find = treasury.find_series

    def early(*given):
        found = find(*given)
        if isinstance(found, str):
            return found
        return replace(found, target=found.target - timedelta(1))

    monkeypatch.setattr(treasury, "find_series", early)
    assert try_treasury.main() == 1
    assert "- 0: right\n- 21: WRONG\n" in capsys.readouterr().out


def test_without_the_file(official, capsys):
    assert try_treasury.main() == 1
    out = capsys.readouterr().out
    assert (
        out
        == "The file of the Treasury was not read: the site answered with error 404\n"
    )


def test_the_motor_accepts_these_series(published):
    """The season has questions like them, so they have to pass its rules."""
    for closed in WITH:
        question, web = try_treasury.question_of(closed), Web()
        today = closed.day - try_treasury.BEFORE
        yields = treasury.look(treasury.named(question), web, today)
        found = treasury.find_series(question, [], yields, today)
        curve = evaluate(found.series, found.target, question)
        assert curve.steps <= MOST_STEPS and curve.every > 1
