"""The free test of the notes about money, first against a simulated site."""

import json
import re

import pytest
from conftest import typical_posts
from fake_models import KEY, THOUGHTS
from fake_site import COMMENT, FORECAST, NOTE, TOKEN, FakeSite, post

import try_spending
from red_bot import ensemble, models
from red_bot.runner import NOT_STORED
from red_bot.spending import MARK, Spending, write
from try_spending import STEPS

SPARE = 5  # the last yes or no question of the typical posts. A normal run picks 2


@pytest.fixture
def attempt(start, monkeypatch):
    """A simulated site, and a function that runs the whole test against it."""
    monkeypatch.delenv(try_spending.NAME_OF_KEY, raising=False)

    def begin(posts=None, **options):
        site, _ = start(posts, **options)
        return site, lambda: try_spending.main(site.url, pause=0)

    return begin


def leave_a_note(site: FakeSite, number: int) -> None:
    text = write(Spending(number + 5000, "a", 0.1, done=True))
    entry = {"id": len(site.comments) + 1, "on_post": number, "is_private": True}
    site.comments.append({"text": text, **entry})


def test_the_whole_test(attempt, capfd):
    site, test = attempt()
    assert test() == 0
    said = "".join(capfd.readouterr())
    assert said.count("  ok    ") == len(STEPS) == 5
    assert said.splitlines()[-1] == "The notes about money work on the real site"
    # Every run keeps aside all that is left, and the fourth one never says its cost.
    notes = [
        json.loads(c["text"].removeprefix(MARK).split("\n")[0]) for c in site.notes()
    ]
    assert [(note["dollars"], note["done"]) for note in notes] == [
        (0.75, False),
        (0.03, True),
        (0.72, False),
        (0.03, True),
        (0.69, False),
    ]


def test_it_only_touches_one_question_that_a_normal_run_does_not_pick(attempt):
    site, test = attempt()
    test()
    assert {comment["on_post"] for comment in site.comments} == {SPARE}
    forecasts = [sent for path, body in site.sent if path == FORECAST for sent in body]
    assert [sent["question"] for sent in forecasts] == [SPARE + 5000] * 2


def test_the_comments_say_that_it_is_a_test(attempt):
    site, test = attempt()
    test()
    assert [c["text"] for c in site.explanations()] == [try_spending.COMMENT] * 2
    assert all(comment["is_private"] for comment in site.comments)


def test_the_log_shows_no_forecast_key_or_answer(attempt, capfd):
    _, test = attempt()
    test()
    said = "".join(capfd.readouterr())
    for private in (TOKEN, KEY, THOUGHTS, "0.7,", "0.70", "probability"):
        assert private not in said
    assert re.findall(r"0\.\d+", said) == [
        "0.0300",
        "0.0300",
        "0.0600",
        "0.7500",
        "0.7500",
    ]


def test_nobody_outside_this_machine_is_asked(attempt, monkeypatch):
    """Not even if the key of the real provider is there."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "a real key")
    asked = []
    ask = models._send

    def send(model, *rest):
        asked.append((model.url.rsplit(":", 1)[0], model.key))
        return ask(model, *rest)

    monkeypatch.setattr(models, "_send", send)
    _, test = attempt()
    assert test() == 0
    assert asked == [("http://127.0.0.1", try_spending.NAME_OF_KEY)] * 9


def test_the_simulated_models_have_the_real_prices():
    real, pretended = models.load(), try_spending.simulated("http://127.0.0.1:1")
    assert [(m.input, m.output) for m in pretended] == [
        (m.input, m.output) for m in real
    ]
    assert [m.name for m in pretended] == ["simulated 1", "simulated 2", "simulated 3"]


@pytest.mark.parametrize("used, chosen", [([], 8), ([8], 5)])
def test_it_takes_the_last_question_without_notes(attempt, capsys, used, chosen):
    site, test = attempt([*typical_posts(), post(8, "binary")])
    for number in used:
        leave_a_note(site, number)
    assert test() == 0
    assert f"It uses post {chosen}," in capsys.readouterr().out


@pytest.mark.parametrize("used", [False, True])
def test_without_a_question_to_spare_nothing_is_sent(attempt, capsys, used):
    posts = typical_posts() if used else [post(2, "binary"), post(3, "numeric")]
    site, test = attempt(posts)
    if used:
        leave_a_note(site, SPARE)
    assert test() == 1
    assert "There is no yes or no question to spare" in capsys.readouterr().out
    assert site.sent == []


def test_a_forecast_that_arrives_on_the_second_try_is_fine(attempt, capsys):
    site, test = attempt()
    site.refuse[FORECAST] = [400]
    assert test() == 0
    assert "published on the second try; 3 answers" in capsys.readouterr().out


def test_a_note_that_the_site_does_not_keep_stops_the_test(attempt, capsys):
    site, test = attempt()
    site.forgets = NOTE
    assert test() == 1
    said = capsys.readouterr().out
    assert f"{NOT_STORED}; 0 answers; 0.0000 dollars noted" in said
    assert said.count("FAIL") == 1 and "The rest was not tried." in said
    assert COMMENT not in site.paths() and FORECAST not in site.paths()


def test_a_cost_that_the_site_does_not_keep_is_found(attempt, capsys):
    site, test = attempt()
    site.refuse[NOTE] = [0, 400]  # the first note arrives, and the next one does not
    assert test() == 1
    said = capsys.readouterr().out
    assert "FAIL  a run notes what it spent" in said
    assert "3 answers; 0.7500 dollars noted" in said
    assert "the cost of post 5 was not noted" in said


def test_a_forecast_that_the_site_does_not_keep_is_found(attempt, capsys):
    """The notes are right, but the run did not end as it should."""
    site, test = attempt()
    site.forgets = FORECAST
    assert test() == 1
    said = capsys.readouterr().out
    assert "FAIL  a run notes what it spent" in said
    assert "did not store the forecast; 3 answers; 0.0300 dollars noted" in said


def test_an_answer_that_the_notes_do_not_count_is_found(attempt, monkeypatch, capsys):
    make = ensemble.forecast

    def ask_once_more(question, chosen, dollars):
        make(question, chosen[:1], dollars)  # and nobody notes what it cost
        return make(question, chosen, dollars)

    monkeypatch.setattr(ensemble, "forecast", ask_once_more)
    _, test = attempt()
    assert test() == 1
    said = capsys.readouterr().out
    assert "published and confirmed; 4 answers; 0.0300 dollars noted" in said


def test_a_site_that_does_not_answer(attempt, monkeypatch, capsys):
    site, test = attempt()
    monkeypatch.setattr(site, "get", lambda *_: (500, {"detail": "private text"}))
    assert test() == 1
    said = capsys.readouterr().out
    assert "The test stopped: HTTPError 500" in said and "private text" not in said


def test_needs_the_token_of_a_bot(attempt, monkeypatch, capsys):
    site, test = attempt(is_bot=False)
    assert test() == 2
    assert "This token belongs to a person" in capsys.readouterr().out
    monkeypatch.delenv("METACULUS_TOKEN")
    assert test() == 2
    assert "METACULUS_TOKEN is not set" in capsys.readouterr().out
    assert site.sent == []
