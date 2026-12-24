"""The statistical motor: its seven rules, its curve and the pair of forecasts."""

import itertools
import math
from datetime import date, timedelta
from statistics import median

import numpy as np
import pytest
from fake_site import post, rejection
from forecasting_tools.data_models.data_organizer import DataOrganizer
from scipy import stats

from red_bot import motor
from red_bot.checks import problems
from red_bot.curves import average, curve_from_percentiles, standardize, value_at
from red_bot.motor import (
    DAILY_HOLE,
    FAR,
    FLAT,
    JUMP,
    NO_SOURCE,
    NO_UNIT,
    NOT_A_NUMBER,
    NOTHING_INSIDE,
    PAST,
    REASONS,
    SAME_DATE,
    SEASON,
    TOO_FEW,
    UNEVEN,
    UNPAIRED,
    Kind,
    Predictive,
    Rejection,
    Series,
    evaluate,
    motor_curve,
    pair,
    run_motor,
)

START = date(2025, 1, 1)
VALUES = [100, 102, 101, 105, 107, 106, 110, 108, 112, 115, 113, 117, 120]


def question(limits=(50.0, 250.0), outcomes=200, zero=None, low=True, high=True):
    kind = "numeric" if outcomes == 200 else "discrete"
    raw = post(
        1,
        kind,
        limits=limits,
        outcomes=outcomes,
        zero_point=zero,
        open_low=low,
        open_high=high,
    )
    return raw, DataOrganizer.get_question_from_post_json(raw)


def months(n: int, start: date = START) -> list[date]:
    return [
        date(
            start.year + (start.month - 1 + i) // 12, (start.month - 1 + i) % 12 + 1, 1
        )
        for i in range(n)
    ]


def weekdays(n: int, start: date = date(2026, 6, 1)) -> list[date]:
    days = (start + timedelta(days=i) for i in itertools.count())
    return list(itertools.islice((d for d in days if d.weekday() < 5), n))


def market_days(last: int) -> list[date]:
    """Some 100 weekdays in a row. The last one is a Monday for 0, a Friday for 4."""
    return weekdays(101 + last)


def every(days: int, n: int, start: date = START) -> list[date]:
    return [start + timedelta(days=days * i) for i in range(n)]


def walk(n: int) -> list[float]:
    """A price that starts near 100 and changes about 1% each time."""
    steps = np.random.default_rng(3).normal(0, 0.01, n)
    return (100 * np.exp(np.cumsum(steps))).tolist()


def series(values=VALUES, dates=None, **changes) -> Series:
    fields = {
        "unit": "US dollars",
        "source": "FRED",
        "kind": Kind.PRICE,
        "seasonal": False,
    }
    fields |= changes
    dates = months(len(values)) if dates is None else dates
    return Series(tuple(dates), tuple(values), **fields)


def after(dates: list[date], days: int) -> date:
    return dates[-1] + timedelta(days=days)


def by_hand(values, steps, log=True):
    level = np.log(values) if log else np.asarray(values, float)
    changes = np.diff(level)[-12:]
    scale = changes.std(ddof=1) * math.sqrt(steps + steps**2 / 12)
    return level[-1], steps * changes.mean(), scale


# ---------------------------------------------------------------- a clean series


def test_a_clean_series_passes_every_rule():
    _, q = question()
    found = evaluate(series(), after(months(13), 90), q)  # three months later
    assert isinstance(found, Predictive)
    assert (found.log, found.steps, found.every, found.df) == (True, 3, 1, 11)
    last, center, scale = by_hand(VALUES, 3)
    assert (found.last, found.center, found.scale) == pytest.approx(
        (last, center, scale)
    )


def test_the_curve_is_the_student_t_of_rule_7():
    _, q = question()
    found = evaluate(series(), after(months(13), 31), q)
    last, center, scale = by_hand(VALUES, 1)
    for value in (90.0, 120.0, 150.0):
        expected = stats.t.cdf((math.log(value) - last - center) / scale, 11)
        assert found.cdf([value])[0] == pytest.approx(expected)


def test_only_the_13_most_recent_values_count():
    _, q = question()
    older = [5.0, 900.0, 3.0] * 4  # would fail rule 3, but the motor does not look
    dates = months(len(older) + 13)
    longer, recent = series(older + VALUES, dates), series(VALUES, dates[-13:])
    target = after(dates, 60)
    assert evaluate(longer, target, q) == evaluate(recent, target, q)


def test_the_order_of_the_dates_does_not_matter():
    _, q = question()
    target = after(months(13), 60)
    backwards = series(VALUES[::-1], months(13)[::-1])
    assert evaluate(backwards, target, q) == evaluate(series(), target, q)


# ---------------------------------------------------------------- rule 1: data


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        (series(VALUES[:12]), TOO_FEW),
        (series(VALUES[:-1] + [math.nan]), NOT_A_NUMBER),
        (series([math.inf] + VALUES[1:]), NOT_A_NUMBER),
        (series([None] + VALUES[1:]), NOT_A_NUMBER),
        (series(["n/a"] + VALUES[1:]), NOT_A_NUMBER),
        (series(unit=""), NO_UNIT),
        (series(unit="   "), NO_UNIT),
        (series(source=""), NO_SOURCE),
        (
            Series(tuple(months(12)), tuple(VALUES), "USD", "FRED", Kind.PRICE, False),
            UNPAIRED,
        ),
    ],
    ids=[
        "12 values",
        "nan",
        "infinite",
        "none",
        "text",
        "no unit",
        "blank unit",
        "no source",
        "unpaired",
    ],
)
def test_rule_1_data(given, reason):
    _, q = question()
    assert evaluate(given, after(months(13), 31), q) == Rejection(1, reason)


# ---------------------------------------------------------------- rule 2: dates


def test_rule_2_two_values_on_one_date():
    _, q = question()
    dates = months(13)
    dates[5] = dates[4]
    assert evaluate(series(dates=dates), after(dates, 31), q) == Rejection(2, SAME_DATE)


def test_rule_2_daily_series_skip_weekends():
    _, q = question()
    dates = weekdays(13)
    assert isinstance(evaluate(series(dates=dates), after(dates, 3), q), Predictive)


@pytest.mark.parametrize(("gap", "passes"), [(5, True), (6, False)])
def test_rule_2_daily_series_allow_gaps_of_5_days(gap, passes):
    _, q = question()
    dates = every(1, 13)
    dates[7:] = [d + timedelta(days=gap - 1) for d in dates[7:]]
    found = evaluate(series(dates=dates), after(dates, 2), q)
    assert (
        isinstance(found, Predictive) if passes else found == Rejection(2, DAILY_HOLE)
    )


@pytest.mark.parametrize(("closed", "passes"), [(2, True), (3, False)])
def test_rule_2_the_5_days_of_a_market_series_include_the_weekend(closed, passes):
    _, q = question()
    dates = weekdays(20)  # the last week starts at 15
    del dates[15 : 15 + closed]  # Friday to Wednesday is 5 days; to Thursday, 6
    found = evaluate(series(walk(20 - closed), dates), after(dates, 3), q)
    assert (
        isinstance(found, Predictive) if passes else found == Rejection(2, DAILY_HOLE)
    )


def test_rule_2_a_series_every_two_days_is_not_daily():
    _, q = question()
    dates = every(2, 13)
    dates[7:] = [d + timedelta(days=3) for d in dates[7:]]  # one gap of 5 days
    assert evaluate(series(dates=dates), after(dates, 2), q) == Rejection(2, UNEVEN)


def test_rule_2_other_series_need_even_gaps():
    _, q = question()
    dates = months(14)
    del dates[6]  # a month is missing
    assert evaluate(series(dates=dates), after(dates, 31), q) == Rejection(2, UNEVEN)


@pytest.mark.parametrize(
    ("gap", "passes"), [(3, False), (4, True), (10, True), (11, False)]
)
def test_rule_2_even_means_half_to_one_and_a_half_times_the_median(gap, passes):
    _, q = question()
    dates = every(7, 13)  # weekly
    dates[7:] = [d + timedelta(days=gap - 7) for d in dates[7:]]
    found = evaluate(series(dates=dates), after(dates, 7), q)
    assert isinstance(found, Predictive) if passes else found == Rejection(2, UNEVEN)


# ---------------------------------------------------------------- rule 3: units


@pytest.mark.parametrize(
    ("factor", "passes"), [(5.0, True), (5.01, False), (0.199, False)]
)
def test_rule_3_no_positive_value_changes_more_than_5_times(factor, passes):
    _, q = question(limits=(0.0, 1000.0))
    before = [100.0, 102.0, 101.0, 105.0, 103.0, 100.0]
    values = before + [100.0 * factor * (1 + i / 100) for i in range(7)]
    found = evaluate(series(values), after(months(13), 31), q)
    assert isinstance(found, Predictive) if passes else found == Rejection(3, JUMP)


def test_rule_3_jumps_through_zero_are_not_counted():
    _, q = question(limits=(-10.0, 10.0))
    # -0.1 to -0.6 is six times, but neither value is positive
    values = [0.1, -0.1, -0.6, 2.0, 0.0, 3.0, -1.0, 1.0, 0.25, 0.3, 1.4, 0.5, 0.4]
    assert isinstance(
        evaluate(series(values, kind=Kind.RATE), after(months(13), 31), q), Predictive
    )


@pytest.mark.parametrize(
    ("last", "passes"),
    [(-149.0, True), (-150.0, False), (449.0, True), (450.0, False)],
)
def test_rule_3_the_last_value_is_less_than_one_width_away(last, passes):
    _, q = question(limits=(50.0, 250.0))  # one width is 200
    values = [v - 120 + last for v in VALUES]
    found = evaluate(series(values, kind=Kind.OTHER), after(months(13), 31), q)
    assert isinstance(found, Predictive) if passes else found == Rejection(3, FAR)


# ---------------------------------------------------------------- rule 4: season


def test_rule_4_series_with_a_marked_season_stay_out():
    _, q = question()
    found = evaluate(series(seasonal=True), after(months(13), 31), q)
    assert found == Rejection(4, SEASON)


# ---------------------------------------------------------------- rule 5: transformation


@pytest.mark.parametrize(
    ("kind", "values", "log"),
    [
        (Kind.PRICE, VALUES, True),
        (Kind.COUNT, VALUES, True),
        (Kind.INDEX, VALUES, True),
        (Kind.COUNT, [0] + VALUES[1:], False),  # touches zero
        (Kind.RATE, VALUES, False),
        (Kind.PERCENTAGE, VALUES, False),
        (Kind.OTHER, VALUES, False),
    ],
)
def test_rule_5_logarithms_only_for_positive_counts_prices_and_indices(
    kind, values, log
):
    _, q = question(limits=(0.0, 250.0))
    found = evaluate(series(values, kind=kind), after(months(13), 31), q)
    assert found.log is log
    last, center, scale = by_hand(values, 1, log)
    assert (found.last, found.center, found.scale) == pytest.approx(
        (last, center, scale)
    )


# ---------------------------------------------------------------- rule 6: horizon


@pytest.mark.parametrize("days", [0, -31])
def test_rule_6_the_target_must_come_after_the_last_value(days):
    _, q = question()
    found = evaluate(series(), after(months(13), days), q)
    assert found == Rejection(6, PAST)


@pytest.mark.parametrize(
    ("days", "steps"), [(1, 1), (10, 1), (11, 2), (17, 2), (18, 3), (24, 3)]
)
def test_rule_6_steps_are_whole_median_gaps(days, steps):
    _, q = question()
    dates = every(7, 13)
    found = evaluate(series(dates=dates), after(dates, days), q)
    assert (found.steps, found.every) == (steps, 1)


@pytest.mark.parametrize(("days", "steps", "spacing"), [(5, 3, 1), (7, 2, 2)])
def test_rule_6_halves_round_up(days, steps, spacing):
    _, q = question()
    dates = every(2, 30)  # 2.5 steps of 2 days are 3; 3.5 are 4, which is too far
    found = evaluate(series(VALUES * 2 + VALUES[:4], dates), after(dates, days), q)
    assert (found.steps, found.every) == (steps, spacing)  # 7 days at 4 are 1.75 steps


def test_rule_6_far_targets_use_a_larger_step():
    _, q = question()
    values, dates = walk(400), weekdays(400)
    target = after(dates, 45)
    found = evaluate(series(values, dates), target, q)
    assert found.every > 1 and found.steps <= 3
    kept = values[::-1][:: found.every][::-1]
    assert (found.last, found.center, found.scale) == pytest.approx(
        by_hand(kept, found.steps)
    )
    # the smallest such step: one less leaves the target more than 3 steps away
    shorter = dates[::-1][:: found.every - 1][::-1][-13:]
    gap = median(np.busday_count(a, b) for a, b in itertools.pairwise(shorter))
    assert math.floor(np.busday_count(dates[-1], target) / gap + 0.5) > 3


@pytest.mark.parametrize("last", range(5), ids=["Mon", "Tue", "Wed", "Thu", "Fri"])
def test_rule_6_market_series_pass_from_1_to_30_days(last):
    """At 4, 5 and 6 days they were refused: every second value left uneven gaps."""
    _, q = question()
    dates = market_days(last)
    for days in range(1, 31):
        found = evaluate(series(walk(len(dates)), dates), after(dates, days), q)
        assert isinstance(found, Predictive) and found.steps <= 3, (days, found)


@pytest.mark.parametrize(
    ("last", "days", "steps", "spacing"),
    [
        (4, 3, 1, 1),  # Friday to Monday is one change of the series, not three
        (4, 1, 1, 1),  # on a Saturday, the next value
        (3, 4, 2, 1),  # Thursday to Monday
        (2, 5, 3, 1),  # Wednesday to Monday
        (0, 4, 2, 2),  # Monday to Friday is four changes: two steps of two
        (1, 6, 2, 2),  # Tuesday to Monday
        (0, 7, 3, 2),  # five changes: 2.5 steps of two, rounded up
        (4, 21, 3, 5),  # fifteen changes: three steps of a week
    ],
)
def test_rule_6_market_series_count_from_monday_to_friday(last, days, steps, spacing):
    _, q = question()
    dates = market_days(last)
    values = walk(len(dates))
    found = evaluate(series(values, dates), after(dates, days), q)
    assert (found.steps, found.every) == (steps, spacing)
    kept = values[::-1][::spacing][::-1]
    assert (found.last, found.center, found.scale) == pytest.approx(
        by_hand(kept, steps)
    )


def test_rule_6_a_holiday_does_not_stop_a_market_series():
    _, q = question()
    dates = market_days(0)
    del dates[-4]  # every second value now has a gap of three weekdays
    found = evaluate(series(walk(len(dates)), dates), after(dates, 4), q)
    assert (found.steps, found.every) == (2, 2)


def test_rule_6_daily_series_with_weekends_count_every_day():
    _, q = question()
    dates = every(1, 52)  # a price that trades every day; the last one is a Friday
    given = series(walk(len(dates)), dates)
    assert evaluate(given, after(dates, 3), q).steps == 3
    found = evaluate(given, after(dates, 5), q)
    assert (found.steps, found.every) == (3, 2)


@pytest.mark.parametrize("day", [1, 2], ids=["Sunday", "Saturday"])
def test_rule_6_one_weekend_value_is_enough_to_count_every_day(day):
    _, q = question()
    dates = market_days(4)
    dates[0] -= timedelta(days=day)  # it was a Monday
    assert evaluate(series(walk(105), dates), after(dates, 3), q).steps == 3


def test_rule_6_goes_back_to_rule_1():
    _, q = question()
    dates = every(1, 40)
    found = evaluate(series(VALUES * 3 + VALUES[:1], dates), after(dates, 30), q)
    assert found == Rejection(1, TOO_FEW, resampled=True)


def test_rule_6_the_resampled_series_is_checked_again():
    _, q = question(limits=(0.0, 2000.0))
    values = [100.0] * 30 + [101.0, 102.0]
    values[9] = 900.0  # every 2nd value from the last reaches it; the last 13 do not
    dates = every(1, 32)
    found = evaluate(series(values, dates), after(dates, 6), q)
    assert found == Rejection(3, JUMP, resampled=True)


# ---------------------------------------------------------------- rule 7: curve


@pytest.mark.parametrize(
    ("kind", "values"),
    [
        (Kind.RATE, list(range(100, 113))),
        (Kind.PRICE, [100 * 1.01**i for i in range(13)]),
    ],
    ids=["same difference", "same growth"],
)
def test_rule_7_changes_that_never_vary_give_no_curve(kind, values):
    _, q = question()
    assert evaluate(series(values, kind=kind), after(months(13), 31), q) == Rejection(
        7, FLAT
    )


def test_rule_7_flat_changes_are_found_after_resampling_too():
    _, q = question(limits=(0.0, 100.0))
    dates = every(1, 40)
    flat = series(list(range(40)), dates, kind=Kind.RATE)
    assert evaluate(flat, after(dates, 6), q) == Rejection(7, FLAT, resampled=True)


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_rule_7_the_90_percent_interval_holds_90_percent(steps):
    """With normal changes the predictive is exact: n − 1 degrees of freedom and
    scale s·sqrt(h + h²/n), which counts the error of the estimated trend."""
    _, q = question(limits=(0.0, 400.0))
    rng = np.random.default_rng(steps)
    dates = every(7, 13)
    inside = []
    for _ in range(3000):
        path = 200 + np.cumsum(rng.normal(0.4, 2.0, 13 + steps))
        found = evaluate(
            series(path[:13], dates, kind=Kind.OTHER), after(dates, 7 * steps), q
        )
        inside.append(0.05 < found.cdf([path[-1]])[0] < 0.95)
    assert np.mean(inside) == pytest.approx(0.90, abs=0.02)


# ---------------------------------------------------------------- order and reasons


def test_the_first_rule_that_fails_is_the_one_reported():
    _, q = question()
    dates = months(13)
    dates[3] = dates[2]
    values = VALUES[:9] + [v * 9 for v in VALUES[9:]]
    both = series(values, dates, seasonal=True)  # fails rules 2, 3 and 4
    assert evaluate(both, after(dates, 31), q).rule == 2


def test_reasons_are_fixed_phrases_without_values():
    assert len(set(REASONS)) == len(REASONS)
    for reason in REASONS:
        assert not any(c.isdigit() for c in reason.replace("13", "").replace("5", ""))


# ---------------------------------------------------------------- the motor's curve


RANGES = [(200, None), (200, 0.0), (10, None), (50, None)]


@pytest.mark.parametrize("outcomes,zero", RANGES)
@pytest.mark.parametrize("low,high", itertools.product([True, False], repeat=2))
@pytest.mark.parametrize("kind", [Kind.PRICE, Kind.RATE])
def test_the_motor_curve_is_accepted(outcomes, zero, low, high, kind):
    limits = (1.0, 300.0) if zero == 0.0 else (-20.0, 300.0)
    raw, q = question(limits, outcomes, zero, low, high)
    curve = run_motor(series(kind=kind), after(months(13), 62), q)
    assert problems(q, curve) == []
    assert rejection(raw["question"], {"continuous_cdf": curve}) is None


def test_a_logarithmic_motor_puts_nothing_at_or_below_zero():
    _, q = question(limits=(-20.0, 300.0), low=False)
    curve = run_motor(series(), after(months(13), 31), q)
    below = [c for i, c in enumerate(curve) if value_at(q, i / 200) <= 0]
    assert below[0] == 0 and len(below) == 13
    rises = np.diff(below)  # only the site's minimum rise, the same everywhere
    assert np.ptp(rises) < 1e-9 and rises.max() < 0.001


def test_a_curve_with_nothing_inside_a_closed_range_is_a_rejection(monkeypatch):
    _, q = question(limits=(-20.0, -1.0), low=False, high=False)
    beyond = Predictive(
        log=True, last=4.6, center=0.0, scale=0.1, df=11, steps=1, every=1
    )
    with pytest.raises(ValueError):
        motor_curve(beyond, q)
    monkeypatch.setattr(motor, "evaluate", lambda *_: beyond)
    assert run_motor(series(), after(months(13), 31), q) == Rejection(7, NOTHING_INSIDE)


# ---------------------------------------------------------------- the pair


def model_curves(q, rng, n=3, sure=False):
    widths = rng.uniform(0.0005, 0.003, n) if sure else rng.uniform(0.02, 0.4, n)
    centers = rng.uniform(0.1, 0.9, n)
    return [
        curve_from_percentiles(q, {0.1: value_at(q, c - w), 0.9: value_at(q, c + w)})
        for c, w in zip(centers, widths)
    ]


def buckets(curve):
    return np.diff(curve, prepend=0.0, append=1.0)


@pytest.mark.parametrize("outcomes,zero", RANGES)
@pytest.mark.parametrize("low,high", itertools.product([True, False], repeat=2))
def test_the_motor_never_costs_more_than_ln_4_3(outcomes, zero, low, high):
    limits = (1.0, 300.0) if zero == 0.0 else (-20.0, 300.0)
    raw, q = question(limits, outcomes, zero, low, high)
    rng = np.random.default_rng(outcomes)
    worst, tried = 0.0, 0
    for trial in range(40):
        models = model_curves(q, rng, n=1 + trial % 3, sure=trial % 2 == 0)
        center, width = rng.uniform(-0.5, 1.5), 10 ** rng.uniform(-3, 0)
        grid = np.linspace(0, 1, q.cdf_size)
        try:
            motor_shape = standardize(q, stats.t.cdf((grid - center) / width, 11))
        except ValueError:  # all of it beyond a closed bound: run_motor rejects it
            continue
        tried += 1
        both = pair(models, motor_shape)
        for curve in (both.llm_only, both.with_motor):
            assert problems(q, curve) == []
            assert rejection(raw["question"], {"continuous_cdf": curve}) is None
        alone, mixed = buckets(both.llm_only), buckets(both.with_motor)
        possible = alone > 0  # outside a closed bound nothing can happen
        worst = min(worst, np.log(mixed[possible] / alone[possible]).min())
    assert tried >= 30 and worst >= math.log(3 / 4) - 1e-6


def test_making_only_the_average_valid_would_break_the_bound():
    """Why each curve is made valid before the average."""
    _, q = question()
    grid = np.linspace(0, 1, 201)
    sure = [stats.t.cdf((grid - c) / 0.002, 4) for c in (0.499, 0.5, 0.501)]
    far = stats.t.cdf((grid - 0.85) / 0.05, 4)
    raw = np.mean(sure, axis=0)
    alone = buckets(standardize(q, raw))
    mixed = buckets(standardize(q, 0.75 * raw + 0.25 * far))
    assert np.log(mixed / alone).min() < math.log(3 / 4) - 1  # loses over 1.3 nats
    both = pair([standardize(q, F) for F in sure], standardize(q, far))
    assert (
        np.log(buckets(both.with_motor) / buckets(both.llm_only)).min()
        >= math.log(0.75) - 1e-6
    )


def test_the_motor_weight_is_one_quarter_with_any_number_of_models():
    _, q = question()
    rng = np.random.default_rng(1)
    motor_shape = run_motor(series(), after(months(13), 31), q)
    for n in (1, 2, 3):
        models = model_curves(q, rng, n)
        both = pair(models, motor_shape)
        assert both.llm_only == average(models)
        expected = 0.75 * np.array(average(models)) + 0.25 * np.array(motor_shape)
        assert both.with_motor == pytest.approx(expected, abs=1e-9)
        assert both.sent == both.with_motor


def test_without_the_motor_the_models_alone_are_sent():
    _, q = question()
    models = model_curves(q, np.random.default_rng(2))
    both = pair(models, None)
    assert both.with_motor is None and both.sent == both.llm_only == average(models)
