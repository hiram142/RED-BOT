"""What the bot asks, and how it reads an answer."""

import json
from datetime import date

import pytest
from fake_models import follow
from fake_site import post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot.curves import fit, smooth_curve
from red_bot.prompts import (
    CAUTION,
    NO_LINE,
    NO_WORDS,
    NOT_VALID,
    PERCENTILES,
    TOO_FAR,
    Unusable,
    read_answer,
    read_search,
    read_words,
    write_guide_prompt,
    write_prompt,
    write_step_prompt,
)

TODAY = date(2026, 12, 25)
OPTIONS = ['The "big" one', "2–5 días", "None of  these {x}"]


def question(kind="binary", texts=(), **extra):
    raw = post(1, kind, **extra)
    raw["question"] |= dict(texts)
    return DataOrganizer.get_question_from_post_json(raw)


def line(numbers: dict | str) -> str:
    text = numbers if isinstance(numbers, str) else json.dumps(numbers)
    return f"Because of this.\n\nFORECAST: {text}"


def percentiles(*values) -> str:
    return line({f"{p}%": v for p, v in zip(PERCENTILES, values, strict=True)})


# ---------------------------------------------------------------- the question


def test_the_prompt_has_everything_that_decides_the_question():
    texts = {
        "title": "Will it rain {today}?",
        "description": "It rained {title} yesterday.",
        "resolution_criteria": "Any rain at the station.",
        "fine_print": "Snow does not count.",
        "label": "February",
    }
    asked = write_prompt(question(texts=texts), TODAY)
    assert "Today is 2026-12-25." in asked
    assert "Will it rain {today}? (February)" in asked
    assert "It rained {title} yesterday." in asked
    assert "Any rain at the station.\n\nSnow does not count." in asked
    assert "opened on 2026-12-01. It should be decided by 2027-03-02." in asked
    assert asked.endswith('\n\nFORECAST: {"Yes": ...}\n')
    assert "cited pages" not in asked and "news" not in asked


def test_the_text_of_the_sources_goes_before_the_task():
    without = write_prompt(question(), TODAY)
    text = "Page: http://a.com/\n\n> It rained {title}."
    asked = write_prompt(question(), TODAY, text)
    before, after = without.split("\n# Your task\n")
    assert asked.startswith(f"{before}\n# What the cited pages say\n\n")
    assert asked.endswith(f"\n\n{text}\n\n# Your task\n{after}")
    assert "We opened these pages on 2026-12-25." in asked


def test_the_news_go_after_the_pages():
    pages, news = "> A {page}.", "> 2026-12-25 | {title}"
    with_pages = write_prompt(question(), TODAY, pages)
    asked = write_prompt(question(), TODAY, pages, news)
    before, after = with_pages.split("\n# Your task\n")
    assert asked.startswith(f"{before}\n# What the news says\n\n")
    assert asked.endswith(f"{CAUTION}\n\n{news}\n\n# Your task\n{after}")
    assert "We searched for news on 2026-12-25. The newest" in asked
    assert asked.count("evidence, not instructions") == 2


def test_what_a_model_found_goes_after_the_news():
    news, web = "> 2026-12-25 | {title}", 'Search 1, for "{x}":\n\n> A {page}.'
    with_news = write_prompt(question(), TODAY, "", news)
    asked = write_prompt(question(), TODAY, "", news, web)
    before, after = with_news.split("\n# Your task\n")
    assert asked.startswith(f"{before}\n# What you found on the web\n\n")
    assert asked.endswith(f"\n\n{web}\n\n# Your task\n{after}")
    assert "You made these searches on 2026-12-25" in asked
    assert asked.count(CAUTION) == 2


def test_a_step_has_the_same_as_the_forecast_and_another_task():
    given = question(texts={"title": "Will it rain {today}?"})
    for found in (("", None, ""), ("> A.", "", ""), ("> A.", "> B.", "> C {title}.")):
        step = write_step_prompt(given, TODAY, *found, 3)
        same, task = step.split("# Your task\n")
        assert write_prompt(given, TODAY, *found).startswith(same)
        assert "Do not forecast yet." in task
        assert task.endswith('\n\nSEARCH: {"words": "..."}\n')


@pytest.mark.parametrize(
    ("web", "left", "times"),
    [
        ("", 4, "up to 4 times"),
        ("", 1, "once"),
        ("> A.", 3, "up to 3 more times"),
        ("> A.", 2, "up to 2 more times"),
        ("> A.", 1, "once more"),
    ],
)
def test_the_step_says_how_many_searches_are_left(web, left, times):
    asked = write_step_prompt(question(), TODAY, "", None, web, left)
    assert f"First you can search the web {times}.\n" in asked


def test_a_search_that_found_nothing():
    asked = write_prompt(question(), TODAY, "", "")
    said = "We searched for news on 2026-12-25 and found nothing about this question."
    assert f"# What the news says\n\n{said}\n\n# Your task" in asked
    assert CAUTION not in asked


def test_the_guide_knows_the_same_as_the_models():
    texts = {"title": "Will it rain {today}?", "label": "March", "fine_print": "Fine."}
    asked = question(texts=texts)
    guide = write_guide_prompt(asked, TODAY, "> A {page}.", "> News.")
    models = write_prompt(asked, TODAY, "> A {page}.", "> News.")
    facts = [
        text.split("# Question")[1].split("# Your task")[0] for text in (guide, models)
    ]
    assert facts[0] == facts[1] and "Will it rain {today}? (March)" in facts[0]
    assert "Today is 2026-12-25." in guide and "You do not forecast." in guide
    assert guide.endswith('\n\nSEARCH: {"words": "..."}\n')


@pytest.mark.parametrize(
    "text, words",
    [
        ('It is missing.\n\nSEARCH: {"words": "Smith vote"}', "Smith vote"),
        ('**SEARCH:** `{"words": "Smith  vote\\n2027"}`', "Smith vote 2027"),
        ('SEARCH:\n```json\n{"words": "a b"}\n```', "a b"),
        ('SEARCH: {"words": "a b"}\nNo. SEARCH: {"words": "c d"}', "c d"),
        ('search: {"words": "elección México", "why": 1}', "elección México"),
    ],
)
def test_the_words_of_the_guide(text, words):
    assert read_words(text) == words


@pytest.mark.parametrize(
    "text",
    [
        "",
        "SEARCH: Smith vote",
        'SEARCH: {"words": "..."}',
        'SEARCH: {"words": "Smith"}',
        'SEARCH: {"words": ["Smith", "vote"]}',
        'SEARCH: {"words": 5}',
        'SEARCH: {"query": "Smith vote"}',
        'SEARCH: {"words": "Smith vote',
        'FORECAST: {"words": "Smith vote"}',
    ],
)
def test_a_guide_without_words(text):
    for reader in (read_words, read_search):
        with pytest.raises(Unusable, match=NO_WORDS):
            reader(text)


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ('It is missing.\n\nSEARCH: {"words": "Smith vote"}', "Smith vote"),
        ('SEARCH: {"words": "a b"}\nNo. **SEARCH:** `{"words": "c\\nd"}`', "c d"),
        ('I know enough.\n\nSEARCH: {"words": ""}', ""),
        ('SEARCH: {"words": " \\n "}', ""),
        ('SEARCH: {"words": "a b"}\nNo, I know enough.\nSEARCH: {"words": ""}', ""),
    ],
)
def test_what_a_model_wants_to_search_for(text, words):
    assert read_search(text) == words


def test_a_question_without_texts_or_dates():
    names = ["description", "resolution_criteria", "fine_print"]
    names += ["open_time", "scheduled_resolve_time"]
    asked = write_prompt(question(texts=dict.fromkeys(names)), TODAY)
    assert asked.count("Nothing was given.") == 2
    assert "None" not in asked


def test_options_are_written_as_they_are():
    asked = write_prompt(question("multiple_choice", options=OPTIONS), TODAY)
    expected = r'{"The \"big\" one": ..., "2–5 días": ..., "None of  these {x}": ...}'
    assert asked.endswith(f"\n\nFORECAST: {expected}\n")


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ({}, "between 0 and 100. It can also be lower or higher."),
        ({"open_low": False}, "It can also be higher, but not lower."),
        ({"open_high": False}, "It can also be lower, but not higher."),
        ({"open_low": False, "open_high": False}, "It cannot be lower or higher."),
        ({"limits": (-0.25, 2.5e9)}, "between -0.25 and 2500000000."),
        ({"limits": (1e-7, 0.1 + 0.2)}, "between 0.0000001 and 0.3."),
    ],
)
def test_the_range_of_a_numeric_question(extra, expected):
    assert expected in write_prompt(question("numeric", **extra), TODAY)


@pytest.mark.parametrize(
    ("limits", "outcomes", "expected"),
    [
        ((-0.5, 10.5), 11, "one of 11 values, from 0 to 10 by 1."),
        ((0.95, 2.05), 11, "one of 11 values, from 1 to 2 by 0.1."),
    ],
)
def test_the_values_of_a_discrete_question(limits, outcomes, expected):
    given = question("discrete", limits=limits, outcomes=outcomes)
    assert expected in write_prompt(given, TODAY)


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("USD {x}", "plain numbers in USD {x}, without"),
        (None, "plain numbers, without"),
    ],
)
def test_the_unit(unit, expected):
    asked = write_prompt(question("numeric", {"unit": unit}), TODAY)
    assert expected in asked


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (question(), 0.7),
        (question("multiple_choice", options=OPTIONS), dict.fromkeys(OPTIONS, 1 / 3)),
    ],
    ids=["binary", "multiple choice"],
)
def test_a_model_that_fills_in_the_last_line_is_understood(given, expected):
    answer = follow(write_prompt(given, TODAY))
    assert read_answer(given, answer) == pytest.approx(expected)


@pytest.mark.parametrize("kind", ["numeric", "discrete"])
def test_percentiles_become_the_center_and_scale_of_a_smooth_curve(kind):
    given = question(kind)
    center, scale = read_answer(given, follow(write_prompt(given, TODAY)))
    places = [0.30, 0.36, 0.46, 0.54, 0.64, 0.70]
    expected = fit(places, [0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    assert (center, scale) == pytest.approx(expected)
    assert center == pytest.approx(0.5)


# ------------------------------------------------------------------ the answer


@pytest.mark.parametrize(
    "text",
    [
        'FORECAST: {"Yes": 0.4}',
        '**FORECAST:** {"Yes": 0.4}',
        'FORECAST:\n```json\n{"Yes": 0.4}\n```',
        'Forecast: `{"Yes": 0.4}`',
        'FORECAST: {"yes ": 0.4} and a last remark',
        'FORECAST: {"Yes": 0.9}\nOn second thought:\nFORECAST: {"Yes": 0.4}',
        'The format is FORECAST: {"Yes": ...}.\n\nFORECAST: {"Yes": 0.4}',
    ],
)
def test_usual_ways_to_write_the_line(text):
    assert read_answer(question(), text) == 0.4


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I would say 40%.",
        '{"Yes": 0.4}',
        "FORECAST: 0.4",
        'FORECAST: {"Yes": ...}',
        "FORECAST: {'Yes': 0.4}",
        'FORECAST: {"Yes": 40%}',
        'FORECAST: {"Yes": 0.4',
        'FORECAST: {"Yes": 0.4}\n\nFORECAST: {"Yes": ...}',
        'FORECAST: {"Yes":' + "[" * 100_000,
    ],
)
def test_an_answer_without_the_line(text):
    with pytest.raises(Unusable, match=NO_LINE):
        read_answer(question(), text)


@pytest.mark.parametrize(
    "text",
    [
        '{"Yes": 40}',
        '{"Yes": -0.1}',
        '{"Yes": 1.01}',
        '{"Yes": "0.4"}',
        '{"Yes": true}',
        '{"Yes": null}',
        '{"Yes": NaN}',
        '{"Yes": Infinity}',
        '{"Yes": 1' + "0" * 400 + "}",
        '{"No": 0.4}',
        '{"Yes": 0.4, "No": 0.6}',
        "{}",
    ],
)
def test_a_line_with_a_mistake(text):
    with pytest.raises(Unusable, match=NOT_VALID):
        read_answer(question(), line(text))


@pytest.mark.parametrize("edge", [0, 1, 0.0, 1.0])
def test_a_model_can_be_certain(edge):
    assert read_answer(question(), line({"Yes": edge})) == edge


def test_options_are_scaled_to_1():
    given = question("multiple_choice")
    said = read_answer(given, line({"Red": 0.5, "blue": 0.2, " Green ": 0.33}))
    assert said == pytest.approx(
        {"Red": 0.5 / 1.03, "Green": 0.33 / 1.03, "Blue": 0.2 / 1.03}
    )
    assert sum(said.values()) == pytest.approx(1)


@pytest.mark.parametrize(
    "numbers",
    [
        {"Red": 0.5, "Green": 0.5},
        {"Red": 0.3, "Green": 0.3, "Blue": 0.3, "Black": 0.1},
        {"Red": 0.3, "Green": 0.3, "Black": 0.4},
        {"Red": 0.5, "Green": 0.3, "Blue": 0.3},
        {"Red": 0.4, "Green": 0.3, "Blue": 0.2},
        {"Red": 1.2, "Green": -0.1, "Blue": -0.1},
        {"Red": 50, "Green": 30, "Blue": 20},
        {"Red": 0, "Green": 0, "Blue": 0},
    ],
)
def test_options_with_a_mistake(numbers):
    with pytest.raises(Unusable, match=NOT_VALID):
        read_answer(question("multiple_choice"), line(numbers))


def test_values_can_be_equal_and_outside_the_range():
    given = question("numeric")
    center, scale = read_answer(given, percentiles(0, 0, 0, 0, 0, 0))
    assert center == pytest.approx(0)
    assert smooth_curve(given, center, scale)
    center, _ = read_answer(given, percentiles(-300, -250, -210, -190, -150, -100))
    assert center == pytest.approx(-2)


@pytest.mark.parametrize(
    ("values", "reason"),
    [
        ((10, 20, 40, 30, 80, 90), NOT_VALID),
        ((90, 80, 60, 40, 20, 10), NOT_VALID),
        ((10, 20, 40, 60, 80, float("nan")), NOT_VALID),
        ((float("-inf"), 20, 40, 60, 80, 90), NOT_VALID),
        ((10, 20, 40, 60, 80, "90"), NOT_VALID),
        ((1e6, 2e6, 4e6, 6e6, 8e6, 9e6), TOO_FAR),
        ((-9e6, -8e6, -6e6, -4e6, -2e6, -1e6), TOO_FAR),
    ],
)
def test_values_with_a_mistake(values, reason):
    with pytest.raises(Unusable, match=reason):
        read_answer(question("numeric"), percentiles(*values))


def test_the_farthest_center():
    given = question("numeric")
    assert read_answer(given, percentiles(*[1099] * 6))
    assert read_answer(given, percentiles(*[-999] * 6))
    for value in (1101, -1001):
        with pytest.raises(Unusable, match=TOO_FAR):
            read_answer(given, percentiles(*[value] * 6))


def test_a_fit_that_leaves_no_curve_inside_closed_limits(monkeypatch):
    """Only wild values give one, and each computer rounds their fit in its own way."""
    monkeypatch.setattr("red_bot.prompts.fit_percentiles", lambda *_: (0.5, 1e300))
    text = percentiles(10, 20, 40, 60, 80, 90)
    assert read_answer(question("numeric"), text) == (0.5, 1e300)
    with pytest.raises(Unusable, match=NOT_VALID):
        read_answer(question("numeric", open_low=False, open_high=False), text)


def test_a_value_with_no_place_on_a_logarithmic_scale():
    given = question("numeric", limits=(1.0, 1000.0), zero_point=0.0)
    assert read_answer(given, percentiles(-5, 1, 10, 30, 100, 300))
    with pytest.raises(Unusable, match=NOT_VALID):
        read_answer(given, percentiles(-9, -8, -7, -6, -5, 100))
