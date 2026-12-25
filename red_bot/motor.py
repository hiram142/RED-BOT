"""The statistical motor, the experiment that RED-BOT runs.

From a public series, a Student-t predictive curve for the value that resolves a
question. Seven rules, fixed in advance, run in their order, and the first one
that fails stops the motor: its number and a fixed reason go to the report of
questions left out. Reasons never contain values, because run logs are public.
"""

import math
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from itertools import pairwise
from statistics import median

import numpy as np
from forecasting_tools.data_models.questions import NumericQuestion
from scipy import stats

from red_bot.curves import average, standardize, value_at

VALUES = 13  # rule 1: the motor uses the 13 most recent values, that is, 12 changes
LONGEST_DAILY_GAP = 5  # rule 2, in days
EVEN_GAPS = (0.5, 1.5)  # rule 2, other series: each gap against the median gap
LARGEST_JUMP = 5  # rule 3: times a positive value may grow or shrink from the last one
WIDTHS_AWAY = 1  # rule 3: how far the last value may be from the range, in widths
MOST_STEPS = 3  # rule 6
MOTOR_WEIGHT = 0.25  # in the average with the models' curves


class Kind(StrEnum):
    """What a series measures. Rule 5 takes logarithms only of the first three."""

    COUNT = "count"
    PRICE = "price"
    INDEX = "index"
    RATE = "rate"
    PERCENTAGE = "percentage"
    OTHER = "other"


LOGARITHMIC = frozenset({Kind.COUNT, Kind.PRICE, Kind.INDEX})


@dataclass(frozen=True)
class Series:
    """A public series, as the forecasters report it. The dates may come in any order."""

    dates: tuple[date, ...]
    values: tuple[float, ...]
    unit: str
    source: str
    kind: Kind
    seasonal: bool  # rule 4: a marked season, such as rain, travel or ice


# One fixed phrase per reason, so that a report can count them and a log can show them.
UNPAIRED = "dates and values do not pair up"
TOO_FEW = "fewer than 13 values"
NOT_A_NUMBER = "a value is not a finite number"
NO_UNIT = "the series has no unit"
NO_SOURCE = "the series has no source"
SAME_DATE = "two values share a date"
DAILY_HOLE = "a daily series has a gap longer than 5 days"
UNEVEN = "the gaps between dates are uneven"
JUMP = "a value changes more than 5 times from the one before"
FAR = "the last value is more than one width away from the range"
SEASON = "the series has a marked season"
PAST = "the question asks about a date the series already covers"
FLAT = "the changes do not vary"
NOTHING_INSIDE = "the curve has no probability inside the range"
REASONS = (UNPAIRED, TOO_FEW, NOT_A_NUMBER, NO_UNIT, NO_SOURCE, SAME_DATE, DAILY_HOLE)
REASONS += (UNEVEN, JUMP, FAR, SEASON, PAST, FLAT, NOTHING_INSIDE)


@dataclass(frozen=True)
class Rejection:
    rule: int  # the first rule that failed, from 1 to 7
    reason: str  # one of REASONS
    resampled: bool = False  # it failed on the series resampled for rule 6


@dataclass(frozen=True)
class Predictive:
    """Rule 7: last value + center + scale × t with df degrees of freedom."""

    log: bool  # rule 5: changes of the logarithm, or plain differences
    last: float  # the last value, after the transformation of rule 5
    center: float  # h × mean change
    scale: float  # s × sqrt(h + h² / n)
    df: int  # n − 1
    steps: int  # h
    every: int  # 1, or k when rule 6 kept every k-th value

    def cdf(self, values) -> np.ndarray:
        x = np.asarray(values, dtype=float)
        if self.log:
            positive = x > 0
            x = np.where(positive, np.log(np.where(positive, x, 1.0)), -np.inf)
        return stats.t.cdf((x - self.last - self.center) / self.scale, self.df)


@dataclass(frozen=True)
class Window:
    """The values that rules 2 to 7 look at: the most recent ones."""

    dates: list[date]
    values: list[float]
    log: bool


def evaluate(
    series: Series, target: date, question: NumericQuestion
) -> Predictive | Rejection:
    """Runs the seven rules in order.

    `target` is the date, on the series' own calendar, of the value that
    resolves the question: for "March 2027 inflation", the date of March.
    """
    if len(series.dates) != len(series.values):
        return Rejection(1, UNPAIRED)
    order = sorted(range(len(series.dates)), key=lambda i: series.dates[i])
    dates = [series.dates[i] for i in order]
    values = [_number(series.values[i]) for i in order]

    window = _rules_1_to_5(series, dates, values, question, resampled=False)
    if isinstance(window, Rejection):
        return window
    weekdays = _skips_weekends(dates)
    steps = _steps(window.dates, target, weekdays)
    if steps is None:
        return Rejection(6, PAST)
    every = 1
    if steps > MOST_STEPS:  # rule 6: a larger step, and back to rule 1
        every = _spacing(dates, target, weekdays)
        dates, values = dates[::-1][::every][::-1], values[::-1][::every][::-1]
        window = _rules_1_to_5(
            series, dates, values, question, resampled=True, weekdays=weekdays
        )
        if isinstance(window, Rejection):
            return window
        steps = _steps(window.dates, target, weekdays)
    return _rule_7(window, steps, every)


def motor_curve(predictive: Predictive, question: NumericQuestion) -> list[float]:
    """The predictive on the question's own scale, as a curve the site accepts."""
    places = np.linspace(0, 1, question.cdf_size)
    return standardize(
        question, predictive.cdf([value_at(question, p) for p in places])
    )


def run_motor(
    series: Series, target: date, question: NumericQuestion
) -> list[float] | Rejection:
    """The motor's curve for a question, or the first rule that its series failed."""
    found = evaluate(series, target, question)
    if isinstance(found, Rejection):
        return found
    try:
        return motor_curve(found, question)
    except ValueError:  # all of it beyond a closed bound: nothing to rescale
        return Rejection(7, NOTHING_INSIDE, found.every > 1)


@dataclass(frozen=True)
class Pair:
    """The two forecasts recorded for a question: with the motor and without it."""

    llm_only: list[float]
    with_motor: list[float] | None  # None when the series did not pass the rules

    @property
    def sent(self) -> list[float]:
        return self.llm_only if self.with_motor is None else self.with_motor


def pair(model_curves: list[list[float]], motor: list[float] | None) -> Pair:
    """Average of the models' valid curves, alone and with the motor at weight 1/4.

    Every bucket of the second keeps at least 3/4 of the first's probability, so
    the motor can never cost more than ln(4/3) = 0.288 nats on a question.
    """
    llm_only = average(model_curves)
    if motor is None:
        return Pair(llm_only, None)
    weights = [1 - MOTOR_WEIGHT, MOTOR_WEIGHT]
    return Pair(llm_only, average([llm_only, motor], weights))


def _rules_1_to_5(
    series: Series,
    dates: list[date],
    values: list[float],
    question: NumericQuestion,
    resampled: bool,
    weekdays: bool = False,
) -> Window | Rejection:
    def failed(rule: int, reason: str) -> Rejection:
        return Rejection(rule, reason, resampled)

    # 1. Data: at least 13 values, with date, unit and source.
    if len(values) < VALUES:
        return failed(1, TOO_FEW)
    if not all(math.isfinite(v) for v in values):
        return failed(1, NOT_A_NUMBER)
    if not series.unit.strip():
        return failed(1, NO_UNIT)
    if not series.source.strip():
        return failed(1, NO_SOURCE)

    # 2. Dates: in strict order. Daily series: gaps of 5 days at most. Others:
    # every gap between 0.5 and 1.5 times the median gap. Once a daily series
    # without weekends is resampled, its gaps are counted from Monday to Friday.
    if any(a == b for a, b in pairwise(dates)):  # dates are sorted by now
        return failed(2, SAME_DATE)
    window = Window(dates[-VALUES:], values[-VALUES:], log=False)
    gaps = _gaps(window.dates, weekdays)
    typical = median(gaps)
    if typical <= 1:
        if max(gaps) > LONGEST_DAILY_GAP:
            return failed(2, DAILY_HOLE)
    elif not all(EVEN_GAPS[0] * typical <= g <= EVEN_GAPS[1] * typical for g in gaps):
        return failed(2, UNEVEN)

    # 3. Units: no positive value changes more than 5 times from the one before,
    # and the last value is less than one width away from the question's range.
    for a, b in pairwise(window.values):
        if a > 0 and b > 0 and max(a / b, b / a) > LARGEST_JUMP:
            return failed(3, JUMP)
    low, high = question.lower_bound, question.upper_bound
    where = (window.values[-1] - low) / (high - low)
    if not -WIDTHS_AWAY < where < 1 + WIDTHS_AWAY:
        return failed(3, FAR)

    # 4. Season: series with a marked season stay out in this version.
    if series.seasonal:
        return failed(4, SEASON)

    # 5. Transformation: logarithms for positive counts, prices and indices;
    # plain differences for rates, percentages and series that touch zero.
    log = series.kind in LOGARITHMIC and all(v > 0 for v in window.values)
    return Window(window.dates, window.values, log)


def _number(value) -> float:
    """A value as a float. Text such as "n/a" becomes NaN, which rule 1 refuses."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _skips_weekends(dates: list[date]) -> bool:
    """A daily series with nothing on Saturdays or Sundays, such as a market price.

    From Friday to Monday it changes once, not three times, so rule 6 counts its
    days from Monday to Friday. Holidays are not taken out.
    """
    daily = median(_gaps(dates[-VALUES:])) <= 1
    return daily and all(day.weekday() < 5 for day in dates)


def _days(start: date, end: date, weekdays: bool) -> int:
    return int(np.busday_count(start, end)) if weekdays else (end - start).days


def _gaps(dates: list[date], weekdays: bool = False) -> list[int]:
    return [_days(a, b, weekdays) for a, b in pairwise(dates)]


def _steps(dates: list[date], target: date, weekdays: bool) -> int | None:
    """Rule 6: whole steps of the median gap from the last value to the target.

    Halves round up, and a target after the last value is at least one step away.
    None when the series already covers the target's date.
    """
    if target <= dates[-1]:
        return None
    step = median(_gaps(dates[-VALUES:], weekdays))
    return max(1, math.floor(_days(dates[-1], target, weekdays) / step + 0.5))


def _spacing(dates: list[date], target: date, weekdays: bool) -> int:
    """Rule 6: the smallest k that, keeping every k-th value counted back from the
    last one, leaves the target at most 3 steps away. If the series runs out first,
    rule 1 rejects it on the second pass."""
    every = 2
    while True:
        kept = dates[::-1][::every][::-1]
        if len(kept) < VALUES or _steps(kept, target, weekdays) <= MOST_STEPS:
            return every
        every += 1


def _rule_7(window: Window, steps: int, every: int) -> Predictive | Rejection:
    """t with n − 1 degrees of freedom, center h·x̄ and scale s·sqrt(h + h²/n)."""
    level = np.log(window.values) if window.log else np.asarray(window.values)
    changes = np.diff(level)
    n = len(changes)
    mean, spread = float(changes.mean()), float(changes.std(ddof=1))
    rounding = 1e-12 * max(1.0, float(np.abs(level).max()))
    if not spread > rounding:
        return Rejection(7, FLAT, every > 1)
    return Predictive(
        log=window.log,
        last=float(level[-1]),
        center=steps * mean,
        scale=spread * math.sqrt(steps + steps**2 / n),
        df=n - 1,
        steps=steps,
        every=every,
    )
