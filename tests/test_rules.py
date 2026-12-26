"""The limits that the team agreed on."""

import math
import re
from pathlib import Path

import pytest
from fake_site import post, rejection
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot.checks import NOT_A_NUMBER, problems
from red_bot.rules import (
    ALLOWED_TOURNAMENTS,
    CLOSED_SITES,
    MOST_PER_QUESTION,
    MOST_TRIES,
    TEST_AREA,
    NotAllowed,
    is_closed,
)
from red_bot.site import Site

WORKFLOWS = Path(__file__).parent.parent / ".github" / "workflows"


@pytest.mark.parametrize(
    "tournament",
    ["minibench", 33121, "fall-futureeval-2026", "spring-futureeval-2027", "", None],
)
def test_other_tournaments_are_refused(tournament):
    # The address leads nowhere, so a request would give a different error.
    with pytest.raises(NotAllowed):
        Site("token", "http://127.0.0.1:1", 0).open_questions(tournament)


def test_only_the_test_area_is_on_the_list():
    assert ALLOWED_TOURNAMENTS == {TEST_AREA} == {"bot-testing-area"}


def test_the_environment_cannot_redirect_the_token(monkeypatch):
    monkeypatch.setenv("METACULUS_API_BASE_URL", "https://example.com")
    assert Site("token").base_url == "https://www.metaculus.com/api"


def even(outcomes, start=0.0, end=1.0):
    return [start + (end - start) * i / outcomes for i in range(outcomes + 1)]


BAD_CURVES = {
    "short": even(100, 0.01, 0.99),
    "flat": [0.01] * 100 + even(100, 0.01, 0.99),
    "steep": even(100, 0.01, 0.1) + even(99, 0.9, 0.99),
    "nothing below": even(200, 0.0, 0.99),
    "nothing above": even(200, 0.01, 1.0),
    "falling": even(200, 0.99, 0.01),
}


@pytest.mark.parametrize("points", BAD_CURVES.values(), ids=BAD_CURVES)
def test_bad_curves_are_caught_before_the_site_sees_them(points):
    raw = post(1, "numeric")
    assert rejection(raw["question"], {"continuous_cdf": points})
    assert problems(DataOrganizer.get_question_from_post_json(raw), points)


@pytest.mark.parametrize("place", [0, 100, 200], ids=["first", "middle", "last"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_curves_with_values_that_are_not_numbers_are_caught(place, value):
    points = even(200, 0.01, 0.99)
    points[place] = value
    question = DataOrganizer.get_question_from_post_json(post(1, "numeric"))
    assert problems(question, points) == [NOT_A_NUMBER]


@pytest.mark.parametrize("p", [0, 0.0009, 0.9991, 1, math.nan, math.inf, -math.inf])
def test_bad_probabilities_are_caught(p):
    assert problems(DataOrganizer.get_question_from_post_json(post(1, "binary")), p)


@pytest.mark.parametrize(
    "given",
    [
        {"Red": 0.5, "Green": 0.5},
        {"Red": 0.4, "Green": 0.4, "Blue": 0.4},
        {"Red": 0.0, "Green": 0.5, "Blue": 0.5},
        {"Red": math.nan, "Green": 0.5, "Blue": 0.5},
        {"Red": math.inf, "Green": 0.5, "Blue": 0.5},
    ],
)
def test_bad_options_are_caught(given):
    assert problems(
        DataOrganizer.get_question_from_post_json(post(1, "multiple_choice")), given
    )


def test_the_closed_sites_with_their_parts():
    for site in CLOSED_SITES:
        assert is_closed(site) and is_closed(f"data.{site}")
        assert not is_closed(f"not{site}") and not is_closed(f"{site}.example")
    assert not is_closed("") and not is_closed("example.com")


def test_the_token_is_only_used_when_someone_presses_run():
    triggers = {}
    for file in WORKFLOWS.iterdir():
        block = re.search(r"^on:\n((?: .*\n)+)", file.read_text(), re.MULTILINE)[1]
        triggers[file.name] = re.findall(r"^  (\w+):", block, re.MULTILINE)
    assert triggers == {
        "read_sources.yml": ["workflow_dispatch", "pull_request"],
        "schedule_check.yml": ["pull_request", "schedule"],
        "test_area.yml": ["workflow_dispatch"],
        "tests.yml": ["push", "pull_request"],
    }
    for name in ("read_sources.yml", "schedule_check.yml", "tests.yml"):
        text = (WORKFLOWS / name).read_text()
        assert "secrets" not in text and "TOKEN" not in text
    # And no run can reach a key that costs money.
    text = "".join(file.read_text() for file in WORKFLOWS.iterdir())
    assert set(re.findall(r"secrets\.(\w+)", text)) == {"METACULUS_TOKEN"}


def test_the_schedule_check_has_a_line_for_each_half_hour_and_stops_after_january():
    text = (WORKFLOWS / "schedule_check.yml").read_text()
    lines = re.findall(r'- cron: "(\d+) (\d+) \* 1,12 \*"', text)
    assert text.count("cron:") == len(lines) == 48
    minutes = {60 * int(hour) + int(minute) for minute, hour in lines}
    assert minutes == {7 + 30 * half_hour for half_hour in range(48)}
    assert "\npermissions: {}\n" in text


def test_the_limits_of_money():
    assert (MOST_PER_QUESTION, MOST_TRIES) == (0.75, 6)


def test_workflow_actions_are_pinned():
    text = "".join(file.read_text() for file in WORKFLOWS.iterdir())
    versions = re.findall(r"uses: \S+@(\S+)", text)
    assert len(versions) == 6
    assert all(re.fullmatch("[0-9a-f]{40}", version) for version in versions)
