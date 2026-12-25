"""Whole runs of the bot, with the real library, against the fake site."""

import math
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import typical_posts
from fake_site import SEASON, TOKEN, group, post

from red_bot.checks import NOT_A_NUMBER

FORECAST, COMMENT = "questions/forecast", "comments/create"


def without(kind: str) -> list[dict]:
    return [p for p in typical_posts() if p.get("question", {}).get("type") != kind]


def test_a_dry_run_sends_nothing(start, capsys):
    site, bot = start()
    assert bot() == 0
    assert site.sent == []
    assert "ready: 4 of 4" in capsys.readouterr().out


def test_publishes_the_four_types(start, capsys):
    site, bot = start()
    assert bot("--publish") == 0
    assert site.paths() == [FORECAST, COMMENT] * 4
    assert all(c["is_private"] and c["included_forecast"] for c in site.comments)
    assert "published: 4 of 4" in capsys.readouterr().out


def test_a_second_run_repeats_nothing(start, capsys):
    site, bot = start()
    bot("--publish")
    site.sent.clear()
    site.asked.clear()
    assert bot("--publish") == 0
    assert site.sent == []
    assert capsys.readouterr().out.count("already done") == 4
    # The list already shows the forecasts, so no question is read on its own.
    assert set(site.asked) == {"users/me", "posts", "comments"}


def test_repeat_forecasts_again(start):
    site, bot = start()
    bot("--publish")
    site.sent.clear()
    assert bot("--publish", "--repeat") == 0
    assert site.paths() == [FORECAST, COMMENT] * 4


def test_comments_that_became_public_still_count(start):
    site, bot = start()
    bot("--publish")
    for comment in site.comments:
        comment["is_private"] = False
    site.sent.clear()
    assert bot("--publish") == 0
    assert site.sent == []


def test_questions_inside_a_group(start):
    grouped = group(1, post(11, "binary"), post(12, "binary"))
    others = [post(2, "numeric"), post(3, "discrete"), post(4, "multiple_choice")]
    site, bot = start([grouped, *others])
    assert bot("--publish") == 0
    assert len(site.question(5011)["my_forecasts"]["history"]) == 1
    assert len(site.question(5012)["my_forecasts"]["history"]) == 0
    assert bot("--publish", "--per-type", "2") == 0
    assert len(site.question(5011)["my_forecasts"]["history"]) == 1
    assert len(site.question(5012)["my_forecasts"]["history"]) == 1


def test_another_question_of_the_group_does_not_confirm_a_forecast(start, capsys):
    grouped = group(9, post(11, "binary"), post(12, "binary"))
    site, bot = start([grouped, *without("binary")])
    bot("--publish")
    site.forgets = FORECAST
    assert bot("--publish", "--per-type", "2") == 1
    assert "the site did not store the forecast" in capsys.readouterr().out


@pytest.mark.parametrize("path", [FORECAST, COMMENT])
def test_what_the_site_refuses_gets_a_second_try_at_the_end(start, capsys, path):
    site, bot = start()
    site.refuse[path] = [400]
    assert bot("--publish") == 0
    once = [FORECAST, COMMENT] * 3
    first = [FORECAST] if path == FORECAST else [FORECAST, COMMENT]
    second = [FORECAST, COMMENT] if path == FORECAST else [COMMENT]
    assert site.paths() == first + once + second
    assert len(site.comments) == 4
    assert all(c["included_forecast"] for c in site.comments)
    assert capsys.readouterr().out.count("published on the second try") == 1


@pytest.mark.parametrize("path", [FORECAST, COMMENT])
def test_the_second_try_does_not_repeat_what_the_site_kept(start, path):
    """The site keeps it, but the answer gets lost."""
    site, bot = start(without("binary"))
    answer, lost = site.post, []

    def post_and_lose(where, body):
        status, reply = answer(where, body)
        if where == path and not lost:
            lost.append(where)
            return 400, {}
        return status, reply

    site.post = post_and_lose
    bot("--publish")
    assert lost
    assert sorted(site.paths()) == [COMMENT] * 3 + [FORECAST] * 3
    assert len(site.comments) == 3


def test_a_lost_comment_is_repaired_without_a_second_forecast(start, capsys):
    site, bot = start()
    site.refuse[COMMENT] = [400] * 5
    assert bot("--publish") == 1
    assert site.paths().count(FORECAST) == 4  # the other questions went on
    assert len(site.comments) == 3
    site.sent.clear()
    assert bot("--publish") == 0
    assert site.paths() == [COMMENT]
    assert "was lost" in site.comments[-1]["text"]
    assert all(c["included_forecast"] for c in site.comments)
    assert "comment repaired and confirmed" in capsys.readouterr().out
    site.sent.clear()
    assert bot("--publish") == 0
    assert site.sent == []


def test_a_repair_that_fails_is_tried_again_in_the_next_run(start, capsys):
    site, bot = start()
    site.refuse[COMMENT] = [400] * 8
    assert bot("--publish") == 1
    site.sent.clear()
    site.refuse[COMMENT] = [400] * 4
    assert bot("--publish") == 1
    assert site.paths() == [COMMENT] * 4
    assert "failed while sending the comment: HTTPError 400" in capsys.readouterr().out
    site.forgets = COMMENT
    assert bot("--publish") == 1
    assert "the site did not store the comment" in capsys.readouterr().out
    site.forgets = None
    assert bot("--publish") == 0
    assert site.paths() == [COMMENT] * 12


@pytest.mark.parametrize("comment_lost", [False, True], ids=["commented", "not"])
@pytest.mark.parametrize(
    ("number", "change", "again"),
    [
        (2, {"end_time": 1.0}, True),
        (2, {"end_time": 9e9}, False),
        (2, {"forecast_values": [0.3, 0.7]}, False),
        (4, {"forecast_values": [1 / 3, 1 / 3]}, False),
    ],
    ids=["ended", "ends later", "another forecast", "an option is missing"],
)
def test_any_forecast_that_still_counts_is_kept(
    start, number, change, again, comment_lost
):
    site, bot = start()
    bot("--publish")
    site.question(5000 + number)["my_forecasts"]["latest"] |= change
    if comment_lost:
        site.comments = [c for c in site.comments if c["on_post"] != number]
    site.sent.clear()
    assert bot("--publish") == 0
    expected = [FORECAST, COMMENT] if again else [COMMENT] if comment_lost else []
    assert site.paths() == expected
    assert all(body["on_post"] == number for path, body in site.sent if path == COMMENT)


def test_a_rejected_forecast_gets_no_comment(start):
    site, bot = start()
    site.refuse[FORECAST] = [400] * 5
    assert bot("--publish") == 1
    assert site.paths().count(FORECAST) == 8
    assert site.paths().count(COMMENT) == 3


@pytest.mark.parametrize(
    ("kind", "forecast", "reason"),
    [
        ("binary", lambda _: 1.0, "probability out of range"),
        ("numeric", lambda q: [math.nan] * q.cdf_size, NOT_A_NUMBER),
    ],
    ids=["binary", "numeric"],
)
def test_an_invalid_forecast_is_never_sent(
    start, monkeypatch, capsys, kind, forecast, reason
):
    site, bot = start()
    monkeypatch.setattr("red_bot.runner.fixed_forecast", forecast)
    monkeypatch.setattr("red_bot.runner.QUESTION_TYPES", (kind,))
    assert bot("--publish") == 1
    assert site.sent == []
    out = capsys.readouterr().out
    assert f"invalid: {reason}" in out
    assert "nan" not in out.replace("not a finite number", "")


@pytest.mark.parametrize("path", [FORECAST, COMMENT])
def test_a_yes_from_the_site_is_not_enough(start, capsys, path):
    site, bot = start()
    site.forgets = path
    assert bot("--publish") == 1
    assert capsys.readouterr().out.count("the site did not store the") == 4


def test_a_busy_site_is_tried_again(start):
    site, bot = start()
    site.refuse[FORECAST] = [503, 429]
    assert bot("--publish") == 0
    assert site.paths().count(FORECAST) == 6


def test_logs_hide_forecasts_keys_and_replies(start, capfd):
    options = ["SecretA", "SecretB", "SecretC"]
    site, bot = start(
        [post(4, "multiple_choice", options=options), *without("multiple_choice")]
    )
    site.refuse[FORECAST] = [400] * 8
    assert bot("--publish") == 1
    shown = "".join(capfd.readouterr())
    assert shown.count("failed while sending the forecast: HTTPError 400") == 4
    for private in (TOKEN, "Secret", "refused", "0.333", "0.5", "probability", "cdf"):
        assert private not in shown


def test_the_command_prints_only_its_report(start):
    """Covers messages printed while the library loads, and Python's warnings."""
    site, _ = start()
    code = (
        "import sys, warnings, main; status = main.main([], sys.argv[1], 0); "
        "warnings.warn('a private value', RuntimeWarning); sys.exit(status)"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, site.url],
        cwd=Path(__file__).parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert done.stderr == ""
    assert "private" not in done.stdout


def test_finds_the_types_that_only_appear_on_the_second_page(start, capsys):
    newer = [post(number, "binary") for number in range(10, 130)]
    _, bot = start([*without("binary"), *newer])
    assert bot() == 0
    out = capsys.readouterr().out
    assert "120 binary" in out
    assert "ready: 4 of 4" in out


@pytest.mark.parametrize("status", [404, 500, None], ids=["404", "500", "cut off"])
def test_a_page_that_fails_leaves_a_note(start, capsys, status):
    site, bot = start()
    answer = site.get

    def get(path, query):
        if path != "posts" or query["offset"] == ["0"]:
            return answer(path, query)
        if status is None:
            raise ConnectionResetError
        return status, {}

    site.get = get
    assert bot("--publish") == 0
    out = capsys.readouterr().out
    assert "note  the list of open questions is not complete" in out
    assert "published: 4 of 4" in out


def test_a_complete_list_leaves_no_note(start, capsys):
    _, bot = start()
    assert bot("--publish") == 0
    assert "note" not in capsys.readouterr().out


def test_an_unreadable_question_is_reported(start, capsys):
    broken = post(9, "numeric")
    broken["question"]["scaling"] = {"range_min": "secret value"}
    _, bot = start([*typical_posts(), broken])
    assert bot() == 0  # one broken question does not block the other types
    out = capsys.readouterr().out
    assert "could not read post 9: KeyError" in out
    assert "secret" not in out


def test_only_asks_for_the_test_area(start):
    site, bot = start([*without("binary"), post(8, "binary", tournament=SEASON)])
    assert bot("--publish") == 1
    assert site.question(5008)["my_forecasts"]["latest"] is None


def test_refuses_a_question_from_elsewhere(start, capsys):
    outside = post(2, "binary", tournament=SEASON)
    site, bot = start([*without("binary"), outside], strays=True)
    assert bot("--publish") == 1
    assert site.question(5002)["my_forecasts"]["latest"] is None
    assert "NotAllowed" in capsys.readouterr().out


def test_refuses_a_personal_account(start):
    site, bot = start(is_bot=False)
    assert bot("--publish") == 2
    assert site.sent == []


def test_needs_a_token(start, monkeypatch, capsys):
    _, bot = start()
    monkeypatch.delenv("METACULUS_TOKEN")
    assert bot("--publish") == 2
    assert "not set" in capsys.readouterr().out


def test_a_wrong_token_is_reported(start, monkeypatch, capsys):
    _, bot = start()
    monkeypatch.setenv("METACULUS_TOKEN", "another")
    assert bot() == 1
    assert "403" in capsys.readouterr().out


def test_a_missing_type_fails_the_gate(start, capsys):
    _, bot = start(without("discrete"))
    assert bot() == 1
    assert "ready: 3 of 4" in capsys.readouterr().out
