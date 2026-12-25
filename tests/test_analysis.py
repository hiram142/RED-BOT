"""The season's comparison, on made-up seasons where the answer is known."""

import csv
import json
import math
from bisect import bisect_left
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from fake_site import post
from forecasting_tools.data_models.data_organizer import DataOrganizer

import analyze
from red_bot import analysis
from red_bot.analysis import (
    CANCELED,
    EDITED,
    FEWEST,
    LATE,
    NO_FORECAST,
    NO_PAIR,
    NO_SERIES,
    OTHER_FORECAST,
    UNRESOLVED,
    TooEarly,
    Unexplained,
    baseline_score,
    interval,
    probability,
    rank,
    report,
    sort_out,
    verdict,
)
from red_bot.curves import place, smooth_curve, value_at
from red_bot.motor import TOO_FEW, Kind, Predictive, Rejection
from red_bot.record import Record, write
from red_bot.spending import Spending
from red_bot.spending import write as write_note

SEASON = {
    "id": 33232,
    "type": "tournament",
    "slug": "spring-futureeval-2027",
    "close_date": "2027-05-01T00:00:00Z",
}
CLOSED = datetime(2027, 5, 1, tzinfo=UTC)
DEADLINE = CLOSED + timedelta(days=30)
FORECAST = datetime(2027, 2, 1, 10, tzinfo=UTC)

# On a range from 0 to 100, the models expect about 50 and the motor about 60.
MODELS = {"one": (0.48, 0.05), "two": (0.50, 0.06), "three": (0.52, 0.05)}
MOTOR = Predictive(log=False, last=59, center=1, scale=4, df=11, steps=1, every=1)
RECORD = Record("e78f577", MODELS, MOTOR, "a | b", Kind.RATE)


def entry(number: int, resolution: float | str = 60.0, record=RECORD, **scale) -> dict:
    """A question that the bot forecast, as the site returns it after the season."""
    raw = post(number, scale.pop("type", "numeric"), SEASON, **scale)
    question = raw["question"]
    question |= {
        "status": "resolved",
        "actual_close_time": "2027-02-01T12:00:00Z",
        "resolution": str(resolution),
        "resolution_set_time": "2027-02-10T00:00:00Z",
        "resolution_lower_bound": None,
        "resolution_upper_bound": None,
    }
    curve = record.rebuild(parsed(raw)).sent
    forecast = {"start_time": FORECAST.timestamp(), "end_time": None}
    question["my_forecasts"] = {
        "history": [forecast],
        "latest": {**forecast, "forecast_values": curve},
        "score_data": {"spot_baseline_score": site_score(raw, curve)},
    }
    raw["comments"] = [comment(write(record))]
    return raw


def comment(text: str, created="2027-02-01T10:01:00Z", edited=None) -> dict:
    text = f"The reasoning.\n\n{text}"
    return {"created_at": created, "text_edited_at": edited, "text": text}


def parsed(raw: dict):
    return DataOrganizer.get_question_from_post_json(raw)


def file(posts: list[dict], downloaded: datetime = DEADLINE) -> dict:
    when = downloaded.isoformat()
    return {"tournament": SEASON["slug"], "downloaded": when, "posts": posts}


def bucket(raw: dict) -> int:
    """The bucket of the outcome, found on the list of edges that the site publishes."""
    edges = raw["question"]["scaling"]["continuous_range"]
    resolution = raw["question"]["resolution"]
    if resolution == "below_lower_bound" or resolution == "above_upper_bound":
        return 0 if resolution == "below_lower_bound" else len(edges)
    value = float(resolution)
    if value < edges[0] or value > edges[-1]:
        return 0 if value < edges[0] else len(edges)
    return max(1, bisect_left([edge + 1e-9 * abs(edge) for edge in edges], value))


def site_score(raw: dict, curve: list[float]) -> float:
    """The site's formula: 50 ln(p / q), where q is the same for every bucket."""
    n, k = len(curve) - 1, bucket(raw)
    p = (curve[k] if k <= n else 1) - (curve[k - 1] if k else 0)
    ends = raw["question"]["open_lower_bound"] + raw["question"]["open_upper_bound"]
    return 50 * math.log(p / (0.05 if k in (0, n + 1) else (1 - 0.05 * ends) / n))


# ----------------------------------------------- what a forecast gave to the outcome

SCALES = {
    "numeric": {"limits": (0.0, 100.0)},
    "negative": {"limits": (-5.0, 5.0)},
    "logarithmic": {"limits": (1.0, 1000.0), "zero_point": 0.0},
    "logarithmic from above": {"limits": (-1000.0, -1.0), "zero_point": 0.0},
    "discrete": {"type": "discrete", "limits": (-0.5, 10.5), "outcomes": 11},
    "one side": {"limits": (0.0, 500.0), "open_low": False},
}


@pytest.mark.parametrize("scale", SCALES.values(), ids=SCALES)
def test_the_probability_is_the_one_of_the_right_bucket(scale):
    raw = entry(1, "above_upper_bound", **scale)
    curve = smooth_curve(parsed(raw), 0.4, 0.2)
    edges = raw["question"]["scaling"]["continuous_range"]
    inside = [(a + b) / 2 for a, b in zip(edges, edges[1:], strict=False)]
    wide = edges[-1] - edges[0]
    outcomes = [*inside, *edges[:-1], edges[-1] + wide, "above_upper_bound"]
    if raw["question"]["open_lower_bound"]:
        outcomes += [edges[0] - wide, "below_lower_bound"]
    for resolution in outcomes:
        raw["question"]["resolution"] = str(resolution)
        k = bucket(raw)
        whole = [0, *curve, 1]
        assert probability(parsed(raw), curve) == pytest.approx(whole[k + 1] - whole[k])
        middle = (whole[k + 1] + whole[k]) / 2
        assert rank(parsed(raw), curve) == pytest.approx(middle)
        assert baseline_score(parsed(raw), curve) == pytest.approx(
            site_score(raw, curve)
        )


def test_the_ends_of_the_range_are_inside_it():
    raw = entry(1, 100.0)
    curve = smooth_curve(parsed(raw), 0.4, 0.2)
    assert probability(parsed(raw), curve) == pytest.approx(curve[-1] - curve[-2])
    raw["question"]["resolution"] = "0.0"
    assert probability(parsed(raw), curve) == pytest.approx(curve[1] - curve[0])


@pytest.mark.parametrize("scale", SCALES.values(), ids=SCALES)
def test_an_interval_adds_what_is_inside_it(scale):
    raw = entry(1, "above_upper_bound", **scale)
    curve = smooth_curve(parsed(raw), 0.4, 0.2)
    places = np.linspace(0, 1, len(curve))
    for low, high in ((0.1234, 0.5), (0.3, 0.3001), (0.0, 1.0), (0.0, 0.004)):
        ends = [value_at(parsed(raw), end) for end in (low, high)]
        raw["question"]["resolution_lower_bound"] = str(ends[0])
        raw["question"]["resolution_upper_bound"] = str(ends[1])
        question = parsed(raw)
        a, b = np.interp([place(question, end) for end in ends], places, curve)
        assert probability(question, curve) == pytest.approx(b - a, rel=1e-6)
        assert rank(question, curve) == pytest.approx((a + b) / 2)
        open_ends = question.open_lower_bound + question.open_upper_bound
        even = (1 - 0.05 * open_ends) * (high - low)
        score = 50 * math.log((b - a) / even)
        assert baseline_score(question, curve) == pytest.approx(score, abs=1e-3)


# ------------------------------------------------------------- which questions count


def without_pair(raw):
    raw["comments"] = [comment("Its explanation was lost.")]


def without_forecast(raw):
    raw["question"]["my_forecasts"] = {"history": [], "latest": None}


def withdrawn(raw, hour=11, second=0):  # the question closes at 12
    when = datetime(2027, 2, 1, hour, second=second, tzinfo=UTC)
    raw["question"]["my_forecasts"]["latest"]["end_time"] = when.timestamp()


def withdrawn_at_the_close(raw):
    withdrawn(raw, hour=12)


def without_series(raw):
    raw["comments"] = [comment(write(Record("e78f577", MODELS)))]


def rule_failed(raw):
    failed = Record("e78f577", MODELS, Rejection(1, TOO_FEW, resampled=True), "a | b")
    raw["comments"] = [comment(write(failed))]


def edited(raw):
    raw["comments"][0]["text_edited_at"] = "2027-02-01T11:00:00Z"


def late(raw):
    raw["comments"][0]["created_at"] = "2027-02-01T12:00:01Z"


def another_forecast(raw):
    values = raw["question"]["my_forecasts"]["latest"]["forecast_values"]
    values[100] += 1e-6


def another_length(raw):
    raw["question"]["my_forecasts"]["latest"]["forecast_values"].pop()


def another_scale(raw):
    raw["question"]["scaling"]["zero_point"] = -20.0


def no_model(raw):
    raw["comments"] = [comment(write(Record("e78f577", {"one": None}, MOTOR)))]


def annulled(raw):
    raw["question"]["resolution"] = "annulled"


def ambiguous(raw):
    raw["question"]["resolution"] = "ambiguous"


def impossible(raw):
    raw["question"] |= {"open_upper_bound": False, "resolution": "above_upper_bound"}
    raw["question"]["scaling"]["open_upper_bound"] = False
    curve = RECORD.rebuild(parsed(raw)).sent
    raw["question"]["my_forecasts"]["latest"]["forecast_values"] = curve


def unresolved(raw):
    raw["question"] |= {"resolution": None, "resolution_set_time": None}


def still_open(raw):
    unresolved(raw)
    raw["question"]["actual_close_time"] = None


def resolved_too_late(raw):
    late = DEADLINE + timedelta(seconds=1)
    raw["question"]["resolution_set_time"] = late.isoformat()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (without_forecast, NO_FORECAST),
        (withdrawn, NO_FORECAST),
        (withdrawn_at_the_close, NO_FORECAST),
        (without_pair, NO_PAIR),
        (without_series, NO_SERIES),
        (rule_failed, f"rule 1: {TOO_FEW}"),
        (edited, EDITED),
        (late, LATE),
        (another_forecast, OTHER_FORECAST),
        (another_length, OTHER_FORECAST),
        (another_scale, OTHER_FORECAST),
        (no_model, OTHER_FORECAST),
        (annulled, CANCELED),
        (ambiguous, CANCELED),
        (impossible, CANCELED),
        (unresolved, UNRESOLVED),
        (still_open, UNRESOLVED),
        (resolved_too_late, UNRESOLVED),
    ],
)
def test_each_reason_to_leave_a_question_out(change, reason):
    raw = entry(2)
    change(raw)
    season = sort_out(file([entry(1), raw]))
    assert [question.post for question in season.compared] == [1]
    assert season.left_out == {reason: 1}


def test_the_limits_themselves_still_count():
    raw = entry(1)
    raw["question"]["resolution_set_time"] = DEADLINE.isoformat()
    raw["comments"][0]["created_at"] = raw["question"]["actual_close_time"]
    assert len(sort_out(file([raw])).compared) == 1


def test_a_forecast_that_was_going_to_end_after_the_close_counts():
    raw = entry(1)
    withdrawn(raw, hour=12, second=1)
    assert len(sort_out(file([raw])).compared) == 1


def test_the_last_comment_with_a_record_counts():
    raw = entry(1)
    old = Record("0000000", {"one": (0.2, 0.1)}, MOTOR, "a | b", Kind.RATE)
    raw["comments"] += [
        comment(write(old), created="2027-02-01T09:00:00Z"),
        comment("A note without a record.", created="2027-02-01T11:00:00Z"),
    ]
    assert len(sort_out(file([raw])).compared) == 1


def test_the_notes_about_money_change_nothing():
    raw = entry(1)
    before, after = (
        comment(write_note(Spending(5001, "a", dollars, done)), created=created)
        for dollars, done, created in (
            (0.75, False, "2027-02-01T09:59:00Z"),
            (0.21, True, "2027-02-01T12:30:00Z"),  # after the question closed
        )
    )
    after["text_edited_at"] = "2027-02-01T12:31:00Z"
    expected = sort_out(file([raw])).compared
    raw["comments"] = [before, *raw["comments"], after]
    assert sort_out(file([raw])).compared == expected
    raw["comments"] = [before, after]
    assert sort_out(file([raw, entry(2)])).left_out == {NO_PAIR: 1}


def test_questions_from_before_the_bot_started_are_not_left_out():
    old = entry(1)
    without_forecast(old)
    old["question"]["actual_close_time"] = "2027-02-01T09:59:59Z"
    season = sort_out(file([old, entry(2), post(3, "binary", SEASON)]))
    assert (season.before, season.left_out.total(), season.others) == (1, 0, 1)
    assert season.started == FORECAST


def test_the_bot_starts_with_its_first_forecast_of_any_type():
    first = post(1, "binary", SEASON)
    early = (FORECAST - timedelta(days=1)).timestamp()
    first["question"]["my_forecasts"]["history"] = [{"start_time": early}]
    missed = entry(2)
    without_forecast(missed)
    missed["question"]["actual_close_time"] = "2027-02-01T09:59:59Z"
    season = sort_out(file([first, missed, entry(3)]))
    assert season.left_out == {NO_FORECAST: 1}


def test_a_file_without_forecasts_is_an_error():
    with pytest.raises(ValueError, match="no forecasts"):
        sort_out(file([post(1, "numeric", SEASON)]))


def test_discrete_questions_take_part():
    whole = Predictive(log=False, last=6, center=0, scale=1, df=11, steps=3, every=2)
    record = Record("e78f577", MODELS, whole, "a | b", Kind.COUNT)
    raw = entry(1, 6.0, record, type="discrete", limits=(-0.5, 10.5), outcomes=11)
    [question] = sort_out(file([raw])).compared
    assert (question.kind, question.steps) == ("count", 3)
    assert question.d > 0


def test_two_dates_for_the_close_are_an_error():
    other = entry(2)
    later = {**SEASON, "close_date": "2027-05-02T00:00:00Z"}
    other["projects"] = {"tournament": [later], "default_project": later}
    with pytest.raises(ValueError, match="do not agree"):
        sort_out(file([entry(1), other]))


def test_a_question_from_another_tournament_is_an_error():
    other = post(2, "numeric", {**SEASON, "slug": "minibench"})
    with pytest.raises(ValueError, match="post 2 is not in"):
        sort_out(file([entry(1), other]))


# ------------------------------------------------------------------------- one look


def test_nothing_before_the_tournament_closes():
    with pytest.raises(TooEarly, match="has not closed"):
        sort_out(file([entry(1)], CLOSED - timedelta(seconds=1)))
    assert sort_out(file([entry(1)], CLOSED)).compared


@pytest.mark.parametrize("change", [unresolved, still_open])
def test_nothing_while_a_question_waits(change):
    raw = entry(2)
    change(raw)
    with pytest.raises(TooEarly, match="1 questions .* until 2027-05-31"):
        sort_out(file([entry(1), raw], DEADLINE - timedelta(seconds=1)))
    assert sort_out(file([entry(1), raw], DEADLINE)).left_out == {UNRESOLVED: 1}


def test_a_question_that_is_out_anyway_does_not_hold_the_rest():
    raw = entry(2)
    unresolved(raw)
    without_pair(raw)
    assert sort_out(file([entry(1), raw], CLOSED)).left_out == {NO_PAIR: 1}


def test_stops_if_the_site_has_another_score():
    posts = [entry(number) for number in range(1, 5)]
    for raw in posts[1:3]:
        raw["question"]["my_forecasts"]["score_data"]["spot_baseline_score"] += 1e-4
    with pytest.raises(Unexplained, match=r"posts \[2, 3\]"):
        sort_out(file(posts))


def test_a_score_that_the_site_does_not_publish_is_not_checked():
    raw = entry(1)
    raw["question"]["my_forecasts"]["score_data"] = {}
    season = sort_out(file([raw, entry(2)]))
    assert [question.checked for question in season.compared] == [False, True]


# ------------------------------------------------------------------------ the result


def season_of(outcomes, record=RECORD):
    return sort_out(file([entry(n, x, record) for n, x in enumerate(outcomes, 1)]))


def test_d_is_the_logarithm_of_the_ratio():
    raw = entry(1, 63.2)
    k, two = bucket(raw), RECORD.rebuild(parsed(raw))
    without, with_motor = (c[k] - c[k - 1] for c in (two.llm_only, two.with_motor))
    [question] = sort_out(file([raw])).compared
    assert question.without_motor == pytest.approx(without)
    assert question.with_motor == pytest.approx(with_motor)
    assert question.d == pytest.approx(math.log(with_motor / without))


@pytest.mark.parametrize("truth", ["the motor", "the models"])
def test_recovers_an_effect_that_is_known(truth):
    """The outcomes come from one of the curves, so the average of d has a known value."""
    question = parsed(entry(1))
    two = RECORD.rebuild(question)
    motor = [(w - 0.75 * m) / 0.25 for w, m in zip(two.with_motor, two.llm_only)]
    source = motor if truth == "the motor" else two.llm_only
    p, without, with_motor = map(
        analysis.buckets, (source, two.llm_only, two.with_motor)
    )
    d = np.log(with_motor / without)
    expected, spread = p @ d, math.sqrt(p @ d**2 - (p @ d) ** 2)
    assert (expected > 0) == (truth == "the motor")

    count = 300
    drawn = np.random.default_rng(5).choice(len(p), count, p=np.clip(p, 0, None))
    names = {0: "below_lower_bound", 201: "above_upper_bound"}
    season = season_of([names.get(k, (k - 0.5) / 2) for k in drawn])
    assert season.average == pytest.approx(expected, abs=3 * spread / math.sqrt(count))
    low, high = season.interval
    assert low < expected < high
    assert high - low == pytest.approx(3.29 * spread / math.sqrt(count), rel=0.2)


@pytest.mark.parametrize(
    ("outcomes", "words"),
    [
        ([60.0] * FEWEST, "The motor helped."),
        ([60.0] * (FEWEST - 1), "This season cannot tell."),
        ([48.0] * FEWEST, "The motor hurt."),
        ([60.0, 48.0, 48.0] * 10, "This season cannot tell."),
    ],
    ids=["helped", "too few", "hurt", "both"],
)
def test_the_verdict(outcomes, words):
    season = season_of(outcomes)
    assert verdict(season) == words
    assert f"**{words}**" in report(season)


def test_the_interval_resamples_with_the_fixed_seed():
    values = np.random.default_rng(3).exponential(size=40) - 0.9
    draws = np.random.default_rng(2027).integers(0, 40, (10_000, 40))
    averages = sorted(sum(values[i] for i in draw) / 40 for draw in draws)
    low, high = interval(values)
    assert low == pytest.approx(np.quantile(averages, 0.05))
    assert high == pytest.approx(np.quantile(averages, 0.95))


def test_whole_series_go_together():
    values = np.random.default_rng(4).normal(size=12)
    assert interval(values, [f"{n:02}" for n in range(12)]) == interval(values)
    # Four equal questions about each series say no more than one of them.
    again = interval(np.repeat(values, 4), [f"{n:02}" for n in np.repeat(range(12), 4)])
    assert again == pytest.approx(interval(values))
    alone = interval(np.repeat(values, 4))
    assert again[1] - again[0] > 1.7 * (alone[1] - alone[0])


def test_series_of_different_sizes_count_by_question():
    low, high = interval([1.0, 0.0, 0.0, 0.0], ["a", "b", "b", "b"])
    assert (low, high) == (0.0, 1.0)
    sizes = interval([1.0] * 3 + [0.0], ["a", "a", "a", "b"])
    assert sizes == (0.0, 1.0)
    middle = np.mean([1.0] * 3 + [0.0])
    assert middle == 0.75


def test_the_report_has_every_part():
    failed = {**MODELS, "three": None}
    index = Record("e78f577", failed, MOTOR, "c | d", Kind.INDEX)
    posts = [entry(n, 60.0) for n in range(1, 4)] + [entry(4, 48.0, index)]
    out = [entry(n) for n in range(5, 8)]
    annulled(out[0]), annulled(out[1]), without_series(out[2])
    season = sort_out(file([*posts, *out, post(8, "binary", SEASON)]))
    text = report(season)
    good, bad = season.compared[0].d, season.compared[3].d
    average = (3 * good + bad) / 4
    for line in (
        "Tournament: spring-futureeval-2027. First forecast of the bot: 2027-02-01. "
        "Data downloaded on 2027-05-31.",
        f"The average of d is {average:+.3f} nats per question",
        f"It is worth {50 * average:+.1f} points of peer score per question.",
        "Questions that took part: 4.",
        "| annulled, ambiguous or beyond a closed limit | 2 |",
        "| the bot found no public series | 1 |",
        "In all, 3 numeric and discrete questions. Another 0 closed before the bot's "
        "first forecast. The tournament has 1 questions of other types.",
        "with 2 series.",
        f"| Series: index | 1 | {bad:+.3f} |",
        f"| Series: rate | 3 | {good:+.3f} |",
        f"| Steps ahead: 1 | 4 | {average:+.3f} |",
        f"| No model failed | 3 | {good:+.3f} |",
        # At 60 the motor is at 50% and the models at 93%. At 48, at 1% and 44%.
        "| The motor | 75% | 75% |",
        "| Without the motor | 25% | 100% |",
        "| With the motor | 25% | 100% |",
        "Metaculus publishes its own score for 4 of the 4 forecasts that were sent",
    ):
        assert line in text


@pytest.mark.parametrize("count", [0, 1])
def test_almost_no_questions_still_make_a_report(count):
    out = entry(9)
    annulled(out)
    text = report(sort_out(file([entry(1)] * count + [out])))
    assert f"cannot tell.** Questions that took part: {count}." in text
    assert "| annulled, ambiguous or beyond a closed limit | 1 |" in text


# ----------------------------------------------------------------------- the command


def test_the_command_writes_the_report_and_the_table(tmp_path, capsys):
    data, table = tmp_path / "season.json", tmp_path / "questions.csv"
    data.write_text(json.dumps(file([entry(2, 48.0), entry(1, 60.0)])))
    assert analyze.main([str(data), "--table", str(table)]) == 0
    assert capsys.readouterr().out.startswith("# Did the statistical motor help?")
    rows = list(csv.DictReader(table.open()))
    assert [row["post"] for row in rows] == ["1", "2"]
    for row in rows:
        ratio = float(row["with_motor"]) / float(row["without_motor"])
        assert float(row["d"]) == pytest.approx(math.log(ratio))
    assert (rows[0]["series"], rows[0]["kind"], rows[0]["steps"]) == (
        "a | b",
        "rate",
        "1",
    )


def test_the_command_shows_nothing_before_time(tmp_path, capsys):
    data, table = tmp_path / "season.json", tmp_path / "questions.csv"
    data.write_text(json.dumps(file([entry(1)], CLOSED - timedelta(days=1))))
    assert analyze.main([str(data), "--table", str(table)]) == 1
    shown = capsys.readouterr()
    assert shown.out == ""
    assert shown.err == "The tournament has not closed. Nothing was compared.\n"
    assert not table.exists()
