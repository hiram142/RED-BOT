"""Smooth curves for numeric and discrete questions.

A forecaster gives a few percentiles. A Student-t with 4 degrees of freedom is
fitted to them on the question's own scale, and the result is made to follow the
site's rules. This replaces the library's builder, which joins percentiles with
straight lines and refuses values far outside the range.

Each curve is made valid on its own, before any average. An average of valid
curves is valid too, and it keeps an exact bound: a curve with weight 1/4 can
never cost more than ln(4/3) nats. Making only the average valid can break that
bound when a forecaster is very sure of itself.
"""

import math
from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
from forecasting_tools.data_models.questions import NumericQuestion
from scipy import stats

NU = 4  # degrees of freedom of the smooth curve, fixed in advance
MIN_SCALE = 1e-3  # narrowest curve, in widths of the range, as in the Q1 2025 test

# Most probability in one bucket: 0.2 for 200 buckets, less 5% as in the library.
# With fewer buckets the site allows more, and with 38 or fewer there is no limit.
CAP_FOR_200 = 0.2 * 0.95


def value_at(question: NumericQuestion, place: float) -> float:
    """The value at a place in the range. Handles the site's logarithmic scales."""
    low, high, zero = question.lower_bound, question.upper_bound, question.zero_point
    if zero is None:
        return low + (high - low) * place
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio**place - 1) / (ratio - 1)


def place(question: NumericQuestion, value: float) -> float | None:
    """Where a value sits on the question's scale: 0 at the minimum, 1 at the maximum.

    Places below 0 and above 1 are fine. None means that the value has no place
    on a logarithmic scale, because it is on the other side of its zero point.
    """
    low, high, zero = question.lower_bound, question.upper_bound, question.zero_point
    if zero is None:
        return (value - low) / (high - low)
    ratio = (value - zero) / (low - zero)
    if not ratio > 0:
        return None
    return math.log(ratio) / math.log((high - zero) / (low - zero))


def fit(places: Sequence[float], probabilities: Sequence[float]) -> tuple[float, float]:
    """Center and scale of the Student-t closest to the percentiles (least squares)."""
    quantiles = stats.t.ppf(np.asarray(probabilities, dtype=float), NU)
    design = np.column_stack([np.ones(len(quantiles)), quantiles])
    (center, scale), *_ = np.linalg.lstsq(design, np.asarray(places, float), rcond=None)
    return float(center), max(float(scale), MIN_SCALE)


def fit_percentiles(
    question: NumericQuestion, percentiles: Mapping[float, float]
) -> tuple[float, float]:
    """Center and scale from percentiles given as {probability: value}, e.g. {0.1: 31.5}."""
    pairs = sorted(percentiles.items())
    if len(pairs) < 2:
        raise ValueError("a curve needs at least two percentiles")
    if not all(0 < p < 1 for p, _ in pairs):
        raise ValueError("percentiles must be strictly between 0 and 1")
    if not all(math.isfinite(v) for _, v in pairs):
        raise ValueError("a percentile is not a finite number")
    if any(b < a for (_, a), (_, b) in pairwise(pairs)):
        raise ValueError("values must not go down as the percentile goes up")
    usable = [(p, x) for p, v in pairs if (x := place(question, v)) is not None]
    if len(usable) < 2:
        raise ValueError("fewer than two percentiles fall on the question's scale")
    return fit([x for _, x in usable], [p for p, _ in usable])


def curve_from_percentiles(
    question: NumericQuestion, percentiles: Mapping[float, float]
) -> list[float]:
    """A valid curve from the same percentiles."""
    return smooth_curve(question, *fit_percentiles(question, percentiles))


def smooth_curve(question: NumericQuestion, center: float, scale: float) -> list[float]:
    """A Student-t on the question's scale, as a curve the site accepts."""
    grid = np.linspace(0, 1, question.cdf_size)
    return standardize(question, stats.t.cdf((grid - center) / scale, NU))


def standardize(question: NumericQuestion, cdf: Sequence[float]) -> list[float]:
    """Makes a rising curve follow the site's rules.

    The rules and the method are the ones in the Metaculus API documentation,
    "CDF generation details", which the library also follows: no probability
    beyond a closed bound, a little beyond an open one, a minimum rise at every
    step and a maximum probability per bucket. Tests compare it with the library.
    """
    F = np.asarray(cdf, dtype=float)
    if F.shape != (question.cdf_size,):
        raise ValueError("the curve has the wrong number of points")
    if not np.all(np.isfinite(F)) or F[0] < 0 or F[-1] > 1 or np.any(np.diff(F) < 0):
        raise ValueError("the curve must rise from 0 to 1 with finite numbers")
    low_open, high_open = question.open_lower_bound, question.open_upper_bound

    # Nothing beyond a closed bound: the rest is spread over the range.
    start = 0.0 if low_open else F[0]
    end = 1.0 if high_open else F[-1]
    if not end - start > 0:
        raise ValueError("the curve has no probability inside the range")
    inside = (F - start) / (end - start)

    # A little beyond each open bound, and a minimum rise at every step.
    weight = (
        0.988 if low_open and high_open else 0.989 if low_open or high_open else 0.99
    )
    grid = np.linspace(0, 1, len(F))
    F = weight * inside + 0.01 * grid + (0.001 if low_open else 0.0)

    # Buckets above the cap are cut to it, and what they lose goes to the others
    # in proportion. `stretch` is how much the others grow; it is found by halving.
    pmf = np.diff(F, prepend=0.0, append=1.0)
    cap = CAP_FOR_200 * 200 / (len(F) - 1)

    def capped(stretch: float) -> np.ndarray:
        middle = np.minimum(cap, stretch * pmf[1:-1])
        return np.concatenate([pmf[:1], middle, pmf[-1:]])

    low, high = 1.0, 1.0
    for _ in range(100):  # a rising curve needs far fewer doublings
        if capped(high).sum() >= 1:
            break
        high *= 2
    else:
        raise ValueError("no stretch makes the probabilities add up to 1")
    for _ in range(200):
        middle = (low + high) / 2
        if not low < middle < high:
            break
        low, high = (middle, high) if capped(middle).sum() < 1 else (low, middle)
    pmf = capped(high)  # the side that reaches 1, so no bucket goes over the cap
    pmf[1:-1] *= (F[-1] - F[0]) / pmf[1:-1].sum()
    return np.round(np.cumsum(pmf)[:-1], 10).tolist()


def average(
    curves: Sequence[Sequence[float]], weights: Sequence[float] | None = None
) -> list[float]:
    """Weighted average of valid curves of one question. The result is valid too."""
    if not curves:
        raise ValueError("there is no curve to average")
    if len({len(curve) for curve in curves}) != 1:
        raise ValueError("the curves have different numbers of points")
    if weights is None:
        weights = [1 / len(curves)] * len(curves)
    if (
        len(weights) != len(curves)
        or min(weights) < 0
        or not math.isclose(sum(weights), 1)
    ):
        raise ValueError("weights must be one per curve, not negative, adding up to 1")
    mixed = np.average(np.asarray(curves, dtype=float), axis=0, weights=weights)
    return np.round(mixed, 10).tolist()
