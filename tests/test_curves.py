"""Smooth curves must satisfy the site for any range, not only easy ones."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from fake_site import post, rejection, store
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.numeric_report import NumericDistribution
from scipy import stats

from red_bot.checks import problems
from red_bot.curves import (
    MIN_SCALE,
    NU,
    average,
    curve_from_percentiles,
    fit,
    place,
    standardize,
    value_at,
)
from red_bot.forecasts import FIXED_CURVE, curve

NARROW = {0.1: 0.499, 0.2: 0.4995, 0.4: 0.4999, 0.6: 0.5001, 0.8: 0.5005, 0.9: 0.501}
LOW = {0.1: 0.001, 0.2: 0.002, 0.4: 0.003, 0.6: 0.004, 0.8: 0.005, 0.9: 0.006}
WIDE = {0.1: -0.2, 0.2: 0.0, 0.4: 0.3, 0.6: 0.7, 0.8: 1.0, 0.9: 1.2}
FAR = {0.1: -3.0, 0.2: -1.0, 0.4: 0.5, 0.6: 1.5, 0.8: 3.0, 0.9: 5.0}
SHAPES = {"fixed": FIXED_CURVE, "narrow": NARROW, "low": LOW, "wide": WIDE, "far": FAR}
RANGES = [(200, None), (200, -1.0), (2, None), (5, None), (24, None), (50, None)]
BOUNDS = list(itertools.product([True, False], repeat=2))


def question(outcomes=200, zero=None, low=True, high=True, limits=None):
    kind = "numeric" if outcomes == 200 else "discrete"
    raw = post(
        1,
        kind,
        outcomes=outcomes,
        zero_point=zero,
        open_low=low,
        open_high=high,
        limits=limits,
    )
    return raw, DataOrganizer.get_question_from_post_json(raw)


def accepted(raw: dict, q, points: list[float]) -> bool:
    return (
        problems(q, points) == []
        and rejection(raw["question"], {"continuous_cdf": points}) is None
    )


@pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES)
@pytest.mark.parametrize("outcomes,zero", RANGES)
@pytest.mark.parametrize("low,high", BOUNDS)
def test_curves_are_accepted(shape, outcomes, zero, low, high):
    raw, q = question(outcomes, zero, low, high)
    points = curve(q, shape)
    assert accepted(raw, q, points)

    # Once it is published, the library must still be able to read the question.
    store(raw["question"], {"continuous_cdf": points})
    assert DataOrganizer.get_question_from_post_json(raw).already_forecasted


def test_values_far_outside_a_logarithmic_range_are_accepted():
    """The library refuses these, and long tails get there easily."""
    raw, q = question(zero=-1.0)
    for places in ({0.1: 0.5, 0.9: 1.5}, {0.1: -4.0, 0.5: 0.5, 0.9: 9.0}):
        assert accepted(raw, q, curve(q, places))


@pytest.mark.parametrize("zero", [None, -1.0, 99.0])
def test_places_follow_the_scale_of_the_site(zero):
    low, high = (100.0, 200.0) if zero == 99.0 else (0.0, 100.0)
    raw, q = question(zero=zero, limits=(low, high))
    for i, expected in enumerate(raw["question"]["scaling"]["continuous_range"]):
        assert value_at(q, i / 200) == pytest.approx(expected)


@pytest.mark.parametrize(
    "zero,limits",
    [
        (None, (0, 100)),
        (None, (50, 250)),
        (-1.0, (0, 100)),
        (99.0, (100, 200)),
        (5.0, (1, 4)),
    ],
)
def test_place_undoes_value_at(zero, limits):
    _, q = question(zero=zero, limits=limits)
    for x in np.linspace(-2, 3, 26):
        assert place(q, value_at(q, x)) == pytest.approx(x, abs=1e-9)


def test_values_beyond_the_zero_point_have_no_place():
    _, q = question(zero=-1.0)
    assert place(q, -1.0) is None
    assert place(q, -5.0) is None
    assert place(q, -0.999) is not None


def test_the_fit_finds_the_student_t_behind_the_percentiles():
    probabilities = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9]
    places = 0.37 + 0.08 * stats.t.ppf(probabilities, NU)
    assert fit(places, probabilities) == pytest.approx((0.37, 0.08), abs=1e-12)


def test_the_fit_never_goes_narrower_than_the_minimum():
    assert fit([0.5, 0.5, 0.5], [0.1, 0.5, 0.9]) == pytest.approx((0.5, MIN_SCALE))


@pytest.mark.parametrize(
    ("percentiles", "reason"),
    [
        ({0.5: 10.0}, "at least two"),
        ({0.1: 20.0, 0.9: 10.0}, "must not go down"),
        ({0.0: 10.0, 0.9: 20.0}, "strictly between 0 and 1"),
        ({0.1: 10.0, 1.0: 20.0}, "strictly between 0 and 1"),
        ({0.1: math.nan, 0.9: 20.0}, "not a finite number"),
        ({0.1: 10.0, 0.9: math.inf}, "not a finite number"),
    ],
)
def test_bad_percentiles_are_refused(percentiles, reason):
    _, q = question()
    with pytest.raises(ValueError, match=reason):
        curve_from_percentiles(q, percentiles)


def test_percentiles_beyond_the_zero_point_are_left_out():
    raw, q = question(zero=-1.0)
    with pytest.raises(ValueError):  # only one percentile is left
        curve_from_percentiles(q, {0.1: -3.0, 0.5: -2.0, 0.9: 50.0})
    kept = curve_from_percentiles(q, {0.1: -3.0, 0.5: 20.0, 0.9: 50.0})
    assert kept == curve_from_percentiles(q, {0.5: 20.0, 0.9: 50.0})
    assert accepted(raw, q, kept)


def random_curve(rng, size):
    grid = np.linspace(0, 1, size)
    scale = 10 ** rng.uniform(-3.5, 0.5)
    return stats.t.cdf(
        (grid - rng.uniform(-0.5, 1.5)) / scale, int(rng.integers(1, 30))
    )


@pytest.mark.parametrize("size", [201, 101, 51, 41, 25, 11, 6, 3])
@pytest.mark.parametrize("low,high", BOUNDS)
def test_standardize_matches_the_library(size, low, high):
    """Same rules as the library's `_standardize_cdf`, which the Q1 2025 check used.

    The library stops its search a little earlier, so they can differ by about 1e-6.
    """
    bounds = SimpleNamespace(cdf_size=size, open_lower_bound=low, open_upper_bound=high)
    rng = np.random.default_rng(size)
    for _ in range(60):
        F = random_curve(rng, size)
        if (1.0 if high else F[-1]) - (0.0 if low else F[0]) < 1e-12:
            continue  # nothing inside a closed range: there is nothing to rescale
        ours = standardize(bounds, F)
        theirs = NumericDistribution._standardize_cdf(bounds, list(F))
        assert np.abs(np.array(ours) - theirs).max() < 1e-5


def test_standardize_matches_the_library_exactly_when_no_bucket_is_full():
    bounds = SimpleNamespace(cdf_size=201, open_lower_bound=True, open_upper_bound=True)
    rng = np.random.default_rng(7)
    for _ in range(50):
        grid = np.linspace(0, 1, 201)
        F = stats.t.cdf((grid - rng.uniform(0, 1)) / rng.uniform(0.05, 1), NU)
        theirs = NumericDistribution._standardize_cdf(bounds, list(F))
        assert np.abs(np.array(standardize(bounds, F)) - theirs).max() < 1e-9


@pytest.mark.parametrize(
    "bad",
    [
        [0.5] * 100,  # wrong size
        [math.nan] + [0.5] * 200,
        list(np.linspace(0.9, 0.1, 201)),  # going down
        list(np.linspace(-0.1, 0.9, 201)),  # below 0
    ],
    ids=["size", "nan", "down", "negative"],
)
def test_standardize_refuses_curves_that_are_not_curves(bad):
    _, q = question()
    with pytest.raises(ValueError):
        standardize(q, bad)


def test_standardize_refuses_a_closed_range_with_nothing_inside():
    _, q = question(low=False, high=False)
    with pytest.raises(ValueError):
        standardize(q, [0.0] * 201)


def test_random_percentiles_always_give_curves_the_site_accepts():
    rng = np.random.default_rng(2027)
    shapes = [(o, z, lo, hi) for (o, z), (lo, hi) in itertools.product(RANGES, BOUNDS)]
    for trial in range(1500):
        outcomes, zero, low, high = shapes[trial % len(shapes)]
        raw, q = question(outcomes, zero, low, high)
        probabilities = (
            np.sort(rng.choice(np.arange(1, 100), rng.integers(2, 8), replace=False))
            / 100
        )
        spread = 10 ** rng.uniform(-4, 1)
        places = rng.uniform(-1, 2) + np.sort(rng.normal(0, spread, len(probabilities)))
        places = np.clip(places, -4, 5)  # further out, a log scale hits its zero point
        if rng.random() < 0.2:  # forecasters often repeat a value
            places[rng.integers(1, len(places))] = places[0]
            places = np.sort(places)
        values = {p: value_at(q, x) for p, x in zip(probabilities, places)}
        assert accepted(raw, q, curve_from_percentiles(q, values)), trial


def test_an_average_of_accepted_curves_is_accepted():
    rng = np.random.default_rng(5)
    for outcomes, zero in RANGES:
        for low, high in BOUNDS:
            raw, q = question(outcomes, zero, low, high)
            curves = [
                curve(q, {0.1: x - w, 0.9: x + w})
                for x, w in rng.uniform(0, 1, (4, 2)) / [1, 3]
            ]
            weights = rng.dirichlet(np.ones(4))
            assert accepted(raw, q, average(curves, weights))
            assert accepted(raw, q, average(curves))


@pytest.mark.parametrize(
    "weights", [[0.5, 0.6], [1.5, -0.5], [1.0], [0.25, 0.25, 0.5]], ids=str
)
def test_average_refuses_bad_weights(weights):
    _, q = question()
    curves = [curve(q, FIXED_CURVE), curve(q, WIDE)]
    with pytest.raises(ValueError):
        average(curves, weights)
