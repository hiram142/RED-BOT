"""The record of a forecast, inside the bot's comment."""

import json

import pytest
from fake_site import post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot.curves import average, smooth_curve
from red_bot.motor import (
    TOO_FEW,
    Kind,
    Predictive,
    Rejection,
    motor_curve,
    pair,
)
from red_bot.record import MARK, Record, read, series_name, write

QUESTION = DataOrganizer.get_question_from_post_json(post(1, "numeric"))
MODELS = {"one": (0.1 + 0.2, 1 / 30), "two": (0.41, 0.08), "three": None}
MOTOR = Predictive(
    log=True, last=3.9, center=0.01 / 3, scale=0.07, df=11, steps=2, every=1
)
NAME = "fred.stlouisfed.org/series/dgs10 | percent"
RECORD = Record("e78f577", MODELS, MOTOR, NAME, Kind.PRICE)


@pytest.mark.parametrize(
    "record",
    [
        RECORD,
        Record("e78f577", MODELS, Rejection(1, TOO_FEW, resampled=True), NAME, "rate"),
        Record("e78f577", MODELS),
    ],
    ids=["with a motor", "a rule failed", "no series"],
)
def test_reads_back_what_it_wrote(record):
    comment = f"The reasoning.\n\n{write(record)}"
    assert read(comment) == record
    assert "\n" not in write(record)


def test_rebuilds_the_same_two_forecasts():
    curves = [smooth_curve(QUESTION, *MODELS[name]) for name in ("one", "two")]
    made = pair(curves, motor_curve(MOTOR, QUESTION))
    assert read(write(RECORD)).rebuild(QUESTION) == made
    assert made.llm_only == average(curves)  # the failed model does not count


@pytest.mark.parametrize("motor", [None, Rejection(1, TOO_FEW)])
def test_without_a_motor_there_is_one_forecast(motor):
    two = Record("e78f577", MODELS, motor).rebuild(QUESTION)
    assert two.with_motor is None
    assert two.sent == two.llm_only


def test_no_model_no_forecast():
    with pytest.raises(ValueError, match="no curve"):
        Record("e78f577", {"one": None}, MOTOR).rebuild(QUESTION)


def test_the_last_record_counts():
    """The reasoning comes first, and it may quote a page that holds a false one."""
    false = write(Record("0000000", {"one": (0.9, 0.01)}))
    assert read(f"A page says: {false}\n\n{write(RECORD)}\n") == RECORD


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Fixed forecast of phase 1.",
        MARK,
        MARK + "{",
        MARK + "[]",
        MARK + "null",
        MARK + "{}",
        write(RECORD)[:-1],
        write(RECORD).replace('"last"', '"first"'),
        write(RECORD).replace('"price"', '"weather"'),
        write(RECORD).replace("[0.41, 0.08]", "[0.41]"),
        write(RECORD).replace("[0.41, 0.08]", '["a", 0.08]'),
        write(RECORD).replace("record 1", "record 2"),
    ],
)
def test_anything_else_is_not_a_record(text):
    assert read(text) is None


def test_refuses_numbers_that_are_not_finite():
    with pytest.raises(ValueError):
        write(Record("e78f577", {"one": (float("nan"), 0.1)}))


def test_the_record_is_one_line_of_plain_json():
    line = write(RECORD)
    assert line.startswith(MARK)
    assert json.loads(line.removeprefix(MARK))["models"]["three"] is None
    assert line.isascii()


@pytest.mark.parametrize(
    ("source", "unit"),
    [
        ("https://www.example.org/Series/ABC", "Percent"),
        ("example.org/series/abc/", "percent"),
        ("  HTTP://example.org/series/abc ", " percent. "),
    ],
)
def test_one_name_for_the_same_series(source, unit):
    assert series_name(source, unit) == "example.org/series/abc | percent"


def test_another_unit_or_source_is_another_series():
    names = {
        series_name("example.org/a", "percent"),
        series_name("example.org/b", "percent"),
        series_name("example.org/a", "dollars"),
        series_name("example.org/a?id=1", "percent"),
    }
    assert len(names) == 4
