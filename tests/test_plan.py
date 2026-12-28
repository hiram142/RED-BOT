"""The analysis plan and the code must say the same."""

from fractions import Fraction
from pathlib import Path

import pytest

from red_bot import (
    analysis,
    asknews,
    curves,
    models,
    motor,
    news,
    prompts,
    research,
    rules,
    steps,
    treasury,
    web,
    websearch,
)

ROOT = Path(__file__).parent.parent
PLAN = (ROOT / "ANALYSIS_PLAN.md").read_text("utf-8")
README = (ROOT / "README.md").read_text("utf-8")


@pytest.mark.parametrize(
    "words",
    [
        f"At least {motor.VALUES} values",
        f"which give {motor.VALUES - 1} changes",
        f"no gap longer than {motor.LONGEST_DAILY_GAP} days",
        "between {} and {} times the median gap".format(*motor.EVEN_GAPS),
        f"more than {motor.LARGEST_JUMP} times the one before it",
        f"at most {motor.MOST_STEPS} steps after the last one known",
        f"a Student-t with {motor.VALUES - 2} degrees of freedom",
        f"and {Fraction(motor.MOTOR_WEIGHT)} of the motor's curve",
        f"A Student-t with {curves.NU} degrees of freedom",
        f"a scale of at least {curves.MIN_SCALE} range widths",
        "its {}, {}, {}, {}, {} and {}% percentiles".format(*prompts.PERCENTILES),
        f"a center at most {prompts.FARTHEST} range widths away",
        f"at most {rules.MOST_TOKENS:,} output tokens, reasoning included",
        f"At most {rules.MOST_PER_QUESTION} dollars per question, counting all the runs",
        f"no resolution {analysis.WAIT.days} days after the official close",
        f"fewer than {analysis.FEWEST} questions took part",
        f"we resample the questions {analysis.RESAMPLES:,} times with replacement",
        f"NumPy's `default_rng({analysis.SEED})`",
        "percentiles {} and {} of the averages".format(*analysis.ENDS),
        f"At most {research.MOST_PAGES} pages per question, the ones that its rules cite",
        f"at most {research.MOST_TEXT:,} bytes of their text",
        f"the last {asknews.RECENT} hours with the title of the question",
        f"the last {asknews.ARCHIVE // 24} days with words that",
        f"at most {news.MOST_NEWS:,} bytes of them",
        f"for {len(treasury.CODES)} maturities from 1 month to 30 years",
        "a series of FRED from {} to {}".format(
            *(list(treasury.CODES.values())[n] for n in (0, -1))
        ),
        f"each model can search the web at most {steps.MOST_STEPS} times",
        f"a short answer of at most {steps.STEP_TOKENS:,} tokens",
        f"a lower limit of tokens, but never under {steps.LEAST_TOKENS:,}",
        f"with {steps.EFFORT} reasoning effort",
        f"A search gives at most {websearch.MOST_RESULTS} results "
        f"and {websearch.MOST_BYTES:,} bytes",
    ],
)
def test_the_plan_has_the_numbers_of_the_code(words):
    assert words in PLAN


def test_the_plan_has_the_reasoning_effort_of_the_models():
    efforts = [model.options["reasoning"]["effort"] for model in models.load()]
    assert efforts == ["medium"] * 3
    assert "| Reasoning effort | Medium for the three models." in PLAN


def test_the_readme_has_the_credits_of_a_question():
    assert sum(asknews.CREDITS.values()) == 6
    assert "Each question spends six of the credits" in README


def test_the_readme_has_the_limits_of_the_searches():
    assert steps.MOST_STEPS == 3
    assert "on the web before it forecasts, at most three times" in README
    assert f"never of less than {steps.LEAST_TOKENS:,} tokens" in README
    assert websearch.WebSearch(models.load_search()).most < 0.02
    assert "try_search.py               # costs less than two cents" in README


def test_the_readme_has_a_line_for_each_file():
    files = [*ROOT.glob("*.py"), *(ROOT / "red_bot").glob("[!_]*.py")]
    for file in files:
        assert f"| `{file.relative_to(ROOT).as_posix()}` |" in README


def test_the_readme_has_the_limits_of_a_page():
    assert f"more than {web.PATIENCE} seconds" in README
    assert f"more than {web.MOST_BYTES / 1e6:.0f} MB" in README


def test_the_readme_has_the_limits_of_money():
    assert README.count(f"at most {rules.MOST_PER_QUESTION} dollars") == 2
    assert rules.MOST_TRIES == 6
    assert "At most six runs can try the same question." in README


def test_the_plan_names_the_kinds_of_series_that_use_logarithms():
    assert motor.LOGARITHMIC == {"count", "price", "index"}
    assert "Counts, prices and indices use changes of the logarithm" in PLAN
