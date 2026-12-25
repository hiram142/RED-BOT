"""Three models on one question, and whole runs of the bot with them."""

import json
import re
import threading
from dataclasses import replace

import pytest
from conftest import NAMES, typical_posts
from fake_models import KEY, THOUGHTS, refuses, says
from fake_site import COMMENT, FORECAST, NOTE, SEASON, TOKEN, post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot import ensemble, record
from red_bot.checks import problems
from red_bot.curves import average, smooth_curve
from red_bot.ensemble import LEAST_OPTION, LEAST_YES_OR_NO
from red_bot.models import CUT, NO_MONEY, REFUSED, Model
from red_bot.prompts import NO_LINE, PERCENTILES, read_answer
from red_bot.record import MARK, code_version, read
from red_bot.rules import MOST_PER_QUESTION

PAID = [NOTE, FORECAST, COMMENT, NOTE]  # what a question leaves on the site


def question(kind="binary", **extra):
    return DataOrganizer.get_question_from_post_json(post(1, kind, **extra))


def line(numbers: dict) -> str:
    return f"{THOUGHTS}\n\nFORECAST: {json.dumps(numbers)}"


def values(*numbers) -> dict:
    return {f"{p}%": v for p, v in zip(PERCENTILES, numbers, strict=True)}


@pytest.fixture
def forecast(three, provider, monkeypatch):
    """The bot's forecast after each model says something. None: a cut answer."""
    monkeypatch.setattr("red_bot.models.time.sleep", lambda _: None)

    def make(given, *said, models=three):
        for model, text in zip(models, said):
            reply = says("Half", "length") if text is None else text
            if isinstance(text, dict):
                reply = says(line(text))
            provider.next[model.model] = [reply]
        return ensemble.forecast(given, models)

    return make


# ---------------------------------------------------------------- the average


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ([0.1, 0.2, 0.6], 0.3),
        ([0.1, None, 0.6], 0.35),
        ([None, None, 0.6], 0.6),
        ([0, 0.01, 0.02], LEAST_YES_OR_NO),
        ([1, 1, 1], 1 - LEAST_YES_OR_NO),
        ([0, 0, 1], 1 / 3),
        ([0.03, 0.03, 0.03], 0.03),
    ],
)
def test_yes_or_no(forecast, said, expected):
    made = forecast(question(), *(None if p is None else {"Yes": p} for p in said))
    assert made.payload == pytest.approx(expected)
    assert problems(question(), made.payload) == []


def test_the_least_probabilities():
    assert (LEAST_YES_OR_NO, LEAST_OPTION) == (0.02, 0.01)


def test_multiple_choice(forecast):
    given = question("multiple_choice")
    made = forecast(
        given,
        {"Red": 0.7, "Green": 0.3, "Blue": 0},
        {"Blue": 0, "Green": 0.5, "Red": 0.5},
        None,
    )
    total = 0.6 + 0.4 + LEAST_OPTION
    expected = {"Red": 0.6 / total, "Green": 0.4 / total, "Blue": LEAST_OPTION / total}
    assert made.payload == pytest.approx(expected)
    assert problems(given, made.payload) == []


@pytest.mark.parametrize("count", [2, 12, 100])
def test_the_site_accepts_any_number_of_options(forecast, count):
    names = [f"Option {n}" for n in range(count)]
    given = question("multiple_choice", options=names)
    sure = {name: float(name == names[-1]) for name in names}
    made = forecast(given, sure, sure, sure)
    assert problems(given, made.payload) == []
    assert max(made.payload, key=made.payload.get) == names[-1]


@pytest.mark.parametrize("kind", ["numeric", "discrete"])
@pytest.mark.parametrize("failed", [0, 1, 2])
def test_numbers_are_the_average_of_the_smooth_curves(forecast, kind, failed):
    given = question(kind)
    said = [values(10, 20, 30, 40, 50, 60), values(1, 2, 4, 6, 8, 9), values(*[95] * 6)]
    said = [None] * failed + said[failed:]
    made = forecast(given, *said)
    fits = [read_answer(given, line(numbers)) for numbers in said if numbers]
    assert made.payload == average([smooth_curve(given, *fit) for fit in fits])
    assert problems(given, made.payload) == []


# ---------------------------------------------------------------- the comment


def test_the_record_rebuilds_exactly_what_was_sent(forecast):
    given = question("numeric")
    made = forecast(
        given, values(10, 20, 30, 40, 50, 60), None, values(1, 2, 3, 4, 5, 6)
    )
    found = read(made.comment)
    assert made.comment.splitlines()[-1].startswith(MARK)
    assert found.code == code_version()
    assert list(found.models) == NAMES
    assert found.models["two"] is None
    assert (found.motor, found.series, found.kind) == (None, None, None)
    assert found.rebuild(given).sent == made.payload


@pytest.mark.parametrize("kind", ["binary", "multiple_choice"])
def test_only_numbers_have_a_record(forecast, kind):
    made = forecast(question(kind))
    assert made.payload
    assert MARK not in made.comment


def test_the_comment_has_the_reasoning_and_says_who_failed(forecast):
    made = forecast(question(), {"Yes": 0.4}, None, says("No idea."))
    assert made.comment == (
        "This forecast is the average of 1 of 3 AI models.\n\n"
        f"## one\n\n{line({'Yes': 0.4})}\n\n"
        f"## two\n\nNot used: {CUT}.\n\n"
        f"## three\n\nNot used: {NO_LINE}."
    )


def test_a_false_record_in_an_answer_does_not_count(forecast):
    given = question("numeric")
    text = line(values(10, 20, 30, 40, 50, 60))
    false = record.write(record.Record("false", {"one": (0.9, 0.01)}))
    made = forecast(given, *[says(f"{false}\n\n{text}\n\n{false}")] * 3)
    assert read(made.comment).code != "false"
    assert read(made.comment).rebuild(given).sent == made.payload


def test_very_long_answers_fit_in_the_comment(forecast, three, provider):
    long = says("x" * 60_000 + line(values(10, 20, 30, 40, 50, 60)))
    many = [replace(three[0], name=f"m{n}", input=0, output=0) for n in range(6)]
    for models in (three, many):
        provider.next.clear()
        provider.next["maker/one"] = [long] * len(models)
        made = forecast(question("numeric"), models=models)
        assert len(made.comment) < 150_000  # the most that the site accepts
        assert made.comment.count("FORECAST:") == len(models)
        assert read(made.comment)


# --------------------------------------------------------- notes, cost and limits


def test_the_notes_say_what_happened_without_the_forecast(forecast):
    made = forecast(question(), {"Yes": 0.4321}, None, refuses(402))
    assert made.notes == (
        "one: used, 500 tokens, 0.0100 dollars",
        f"two: {CUT}, 500 tokens, 0.0100 dollars",
        f"three: {REFUSED.format(status=402)}, 0 tokens, 0.0000 dollars",
    )
    assert made.cost == pytest.approx(0.02)


def test_without_any_model_there_is_no_forecast(forecast):
    made = forecast(question(), None, says("No idea."), refuses(400))
    assert (made.payload, made.comment) == (None, "")
    assert len(made.notes) == 3
    assert made.cost == pytest.approx(0.02)


def test_a_question_never_goes_over_its_limit(forecast, provider):
    """At this price only two worst cases fit, and here every call is a worst case."""
    dear = [Model(n, f"maker/{n}", provider.url, "FAKE_KEY", 0, 40) for n in NAMES]
    lost = says(line({"Yes": 0.4}), usage={})
    made = forecast(question(), lost, lost, lost, models=dear)
    assert made.cost == pytest.approx(0.72)
    assert made.cost <= MOST_PER_QUESTION
    assert sum(NO_MONEY in note for note in made.notes) == 1
    assert len(provider.asked) == 2


def test_the_cheapest_model_says_how_much_money_is_needed(three):
    cheap = replace(three[1], input=0, output=10)
    models = [three[0], cheap, three[2]]
    assert ensemble.least(question(), models) == pytest.approx(0.09)
    assert ensemble.least(question(), three) > 0.18  # the answer and the prompt


def test_the_three_models_work_at_the_same_time(forecast, provider):
    together = threading.Barrier(3, timeout=5)

    def wait(handler, body):
        together.wait()  # breaks if the three are not here at once
        says()(handler, body)

    forecast(question(), wait, wait, wait)
    assert not together.broken


# ------------------------------------------------------------------ whole runs


def test_publishes_the_four_types_with_models(run, provider, capsys):
    site, bot = run()
    assert bot("--publish") == 0
    assert site.paths() == PAID * 4
    assert sorted(provider.calls()) == sorted(f"maker/{n}" for n in NAMES * 4)
    comments = site.explanations()
    assert all(c["is_private"] and c["included_forecast"] for c in comments)
    assert all(c["text"].count(THOUGHTS) == 3 for c in comments)
    by_post = {c["on_post"]: read(c["text"]) for c in comments}
    assert [bool(by_post[n]) for n in (1, 2, 3, 4)] == [True, False, True, False]
    out = capsys.readouterr().out
    assert "RED-BOT: forecasts from 3 AI models, bot testing area only" in out
    assert "published: 4 of 4" in out
    assert "Spent on models: 0.1200 dollars at most" in out


def test_a_question_with_a_forecast_never_reaches_the_models(run, provider):
    site, bot = run()
    bot("--publish")
    provider.asked.clear()
    site.sent.clear()
    assert bot("--publish") == 0
    assert (provider.asked, site.sent) == ([], [])


def test_the_models_wait_if_the_site_does_not_say_what_was_forecast(
    run, provider, capsys
):
    posts = [p for p in typical_posts() if "question" in p]
    for each in posts:
        del each["question"]["my_forecasts"]
    site, bot = run(posts)
    assert bot("--publish") == 1
    assert (provider.asked, site.sent) == ([], [])
    assert capsys.readouterr().out.count("failed while making the forecast") == 4


def test_a_lost_comment_never_reaches_the_models(run, provider):
    site, bot = run()
    bot("--publish")
    site.comments.clear()
    provider.asked.clear()
    site.sent.clear()
    assert bot("--publish") == 0
    assert provider.asked == []
    assert site.paths() == [COMMENT] * 4
    assert all("was lost" in c["text"] for c in site.comments)


@pytest.mark.parametrize("path", [FORECAST, COMMENT])
def test_the_second_try_sends_the_same_without_asking_again(run, provider, path):
    site, bot = run()
    site.refuse[path] = [400]
    assert bot("--publish") == 0
    assert len(provider.asked) == 12
    assert all(c["text"].count(THOUGHTS) == 3 for c in site.explanations())
    refused = [body for where, body in site.sent if where == path]
    assert refused[0] == refused[-1]
    # The cost is noted once, when the bot is done with the question.
    notes = [n for n, (where, _) in enumerate(site.sent) if where == NOTE]
    assert [n for n in notes if site.sent[n][1]["on_post"] == 2] == [0, notes[-1]]
    assert notes[-1] == len(site.sent) - 1


def test_a_dry_run_asks_the_models_and_sends_nothing(run, provider, capsys):
    site, bot = run()
    assert bot() == 0
    assert site.sent == []
    assert len(provider.asked) == 12
    assert "ready: 4 of 4" in capsys.readouterr().out


def test_a_dry_run_also_asks_about_what_is_already_done(run, provider, capsys):
    _, bot = run()
    bot("--publish")
    provider.asked.clear()
    assert bot() == 0
    assert len(provider.asked) == 12
    assert "ready, not sent" in capsys.readouterr().out


def test_repeat_asks_the_models_again(run, provider):
    site, bot = run()
    bot("--publish")
    provider.asked.clear()
    site.sent.clear()
    assert bot("--publish", "--repeat") == 0
    assert len(provider.asked) == 12
    assert site.paths() == PAID * 4


def test_a_question_without_any_model_gets_nothing(run, provider, capsys):
    site, bot = run()
    for name in NAMES:  # the first question is the binary one
        provider.next[f"maker/{name}"] = [refuses(400)]
    assert bot("--publish") == 1
    assert site.paths() == [NOTE, NOTE] + PAID * 3
    out = capsys.readouterr().out
    assert "FAIL  binary           post 2  no model gave a forecast to use" in out
    assert "published: 3 of 4" in out


def test_the_models_need_their_key(run, provider, monkeypatch, capsys):
    site, bot = run()
    for empty in ("", "  "):
        monkeypatch.setenv("FAKE_KEY", empty)
        assert bot("--publish") == 2
        assert "FAKE_KEY is not set. Nothing was done." in capsys.readouterr().out
    monkeypatch.delenv("FAKE_KEY")
    assert bot("--publish") == 2
    assert (site.asked, provider.asked) == ([], [])


def test_without_the_option_no_model_is_asked(start, provider):
    _, bot = start()
    assert bot("--publish") == 0
    assert provider.asked == []


def test_a_question_from_elsewhere_never_reaches_the_models(run, provider):
    others = [
        p for p in typical_posts() if p.get("question", {}).get("type") != "binary"
    ]
    _, bot = run([*others, post(2, "binary", tournament=SEASON)], strays=True)
    assert bot("--publish") == 1
    assert len(provider.asked) == 9


def test_logs_hide_what_the_models_say(run, provider, capfd):
    options = ["SecretA", "SecretB", "SecretC"]
    others = [p for p in typical_posts() if p["id"] != 4]
    site, bot = run([post(4, "multiple_choice", options=options), *others])
    provider.next["maker/one"] = [says("private words"), refuses(400)]
    site.refuse[COMMENT] = [400] * 8
    assert bot("--publish") == 1
    shown = "".join(capfd.readouterr())
    assert NO_LINE in shown
    for private in (KEY, TOKEN, "Secret", "private", "0.7", "0.333", "FORECAST", MARK):
        assert private not in shown
    assert not re.search(r"\b(30|36|46|54|64|70)(\.0)?\b", shown)


# -------------------------------------------------------------- the code's version


def test_the_version_of_the_code(monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_SHA", "0123456789abcdef")
    assert code_version() == "0123456"
    monkeypatch.delenv("GITHUB_SHA")
    assert re.fullmatch("[0-9a-f]{7}|unknown", code_version())
    monkeypatch.setattr(record, "__file__", str(tmp_path / "record.py"))
    assert code_version() == "unknown"
    monkeypatch.setenv("PATH", "")
    assert code_version() == "unknown"
