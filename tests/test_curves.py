"""The curve builder must satisfy the site for any range, not only easy ones."""

import itertools

import pytest
from fake_site import post, rejection, store
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot.checks import problems
from red_bot.forecasts import FIXED_CURVE, curve, value_at

NARROW = {0.1: 0.499, 0.2: 0.4995, 0.4: 0.4999, 0.6: 0.5001, 0.8: 0.5005, 0.9: 0.501}
LOW = {0.1: 0.001, 0.2: 0.002, 0.4: 0.003, 0.6: 0.004, 0.8: 0.005, 0.9: 0.006}
WIDE = {0.1: -0.2, 0.2: 0.0, 0.4: 0.3, 0.6: 0.7, 0.8: 1.0, 0.9: 1.2}
RANGES = [(200, None), (200, -1.0), (2, None), (5, None), (24, None), (50, None)]


@pytest.mark.parametrize(
    "shape", [FIXED_CURVE, NARROW, LOW, WIDE], ids=["fixed", "narrow", "low", "wide"]
)
@pytest.mark.parametrize("outcomes,zero", RANGES)
@pytest.mark.parametrize("low,high", itertools.product([True, False], repeat=2))
def test_curves_are_accepted(shape, outcomes, zero, low, high):
    kind = "numeric" if outcomes == 200 else "discrete"
    raw = post(
        1, kind, outcomes=outcomes, zero_point=zero, open_low=low, open_high=high
    )
    question = DataOrganizer.get_question_from_post_json(raw)
    points = curve(question, shape)
    assert problems(question, points) == []
    assert rejection(raw["question"], {"continuous_cdf": points}) is None

    # Once it is published, the library must still be able to read the question.
    store(raw["question"], {"continuous_cdf": points})
    assert DataOrganizer.get_question_from_post_json(raw).already_forecasted


def test_the_library_refuses_values_far_outside_the_range():
    """A limit to solve in phase 2: on logarithmic scales, long tails get there easily."""
    question = DataOrganizer.get_question_from_post_json(
        post(1, "numeric", zero_point=-1.0)
    )
    with pytest.raises(ValueError):
        curve(question, {0.1: 0.5, 0.9: 1.5})


@pytest.mark.parametrize("zero", [None, -1.0, 99.0])
def test_places_follow_the_scale_of_the_site(zero):
    low, high = (100.0, 200.0) if zero == 99.0 else (0.0, 100.0)
    raw = post(1, "numeric", zero_point=zero, limits=(low, high))
    question = DataOrganizer.get_question_from_post_json(raw)
    for i, expected in enumerate(raw["question"]["scaling"]["continuous_range"]):
        assert value_at(question, i / 200) == pytest.approx(expected)
