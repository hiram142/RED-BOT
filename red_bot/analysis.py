"""The season's comparison: did the statistical motor help? See ANALYSIS_PLAN.md.

It works on a file with the tournament's posts, as the site returns them, and the
bot's comments on each one. It asks the site for nothing and sends nothing.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cached_property

import numpy as np
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.questions import NumericQuestion

from red_bot.motor import Rejection, motor_curve
from red_bot.record import read

WAIT = timedelta(days=30)  # for the last resolutions, after the official close
FEWEST = 30  # with fewer questions, the season cannot tell
RESAMPLES = 10_000
SEED = 2027
ENDS = (5, 95)  # percentiles of the averages that make the 90% interval

# Why a question is left out. A series that fails a rule adds "rule N: its reason".
NO_FORECAST = "the bot has no forecast that counts"
NO_PAIR = "the comment does not have the two forecasts"
NO_SERIES = "the bot found no public series"
EDITED = "the comment was edited"
LATE = "the comment came after the question closed"
OTHER_FORECAST = "the comment does not rebuild the forecast that was sent"
CANCELED = "annulled, ambiguous or beyond a closed limit"
UNRESOLVED = "no resolution 30 days after the tournament closed"


class TooEarly(Exception):
    """The comparison is computed once, so nothing is shown before its time."""


class Unexplained(Exception):
    """The site gave a forecast another score than this code, so nothing is shown."""


# ----------------------------------------------- what a forecast gave to the outcome


def buckets(curve: Sequence[float]) -> np.ndarray:
    """Probability below the range, in each bucket inside it, and above it."""
    return np.diff(curve, prepend=0.0, append=1.0)


def outcome(question: NumericQuestion) -> tuple[np.ndarray, np.ndarray]:
    """How much of each bucket is below the outcome, and how much is the outcome.

    These are the rules that Metaculus uses to score. The buckets are equal on the
    question's own scale, linear or logarithmic. The edge between two buckets belongs
    to the lower one, and the lowest value of the range to the first one.
    """
    asked = question.api_json["question"]
    inside = question.cdf_size - 1
    ends = asked.get("resolution_lower_bound"), asked.get("resolution_upper_bound")
    if None not in ends:  # it resolved to an interval: buckets count in proportion
        low, high = (np.clip(_position(question, float(end)), 0, 1) for end in ends)
        left, right = np.arange(inside) / inside, np.arange(1, inside + 1) / inside
        here = np.clip(np.minimum(high, right) - np.maximum(low, left), 0, None)
        below = np.clip(np.minimum(low, right) - left, 0, None)
        return (
            np.concatenate([[1.0], below * inside, [0.0]]),
            np.concatenate([[0.0], here * inside, [0.0]]),
        )
    bucket, every = _bucket(question, asked["resolution"]), np.arange(inside + 2)
    return (every < bucket).astype(float), (every == bucket).astype(float)


def _bucket(question: NumericQuestion, resolution: str) -> int:
    """0 is below the range, 1 to N are inside it, and N + 1 is above it."""
    inside = question.cdf_size - 1
    if resolution == "below_lower_bound":
        return 0
    if resolution == "above_upper_bound":
        return inside + 1
    position = _position(question, float(resolution))
    if position < 0:
        return 0
    if position > 1:
        return inside + 1
    # The site also takes off 1e-10, so that rounding does not move an edge up.
    return max(1, int(position * inside + 1 - 1e-10))


def _position(question: NumericQuestion, value: float) -> float:
    """Place of a value on the question's scale, with the site's own arithmetic.

    `curves.place` is the same formula written in another way. On a logarithmic scale
    the last decimal can differ, and at the top of the range that decides the bucket.
    """
    low, high, zero = question.lower_bound, question.upper_bound, question.zero_point
    width = high - low
    if zero is None:
        return (value - low) / width
    ratio = (high - zero) / (low - zero)
    inner = (value - low) * (ratio - 1) + width
    if not inner > 0:  # on the other side of the zero point, so out of the range
        return -1.0 if value < low else 2.0
    return float((np.log(inner) - np.log(width)) / np.log(ratio))


def probability(question: NumericQuestion, curve: Sequence[float]) -> float:
    """The probability that a curve gave to what happened."""
    _, here = outcome(question)
    return float(here @ buckets(curve))


def rank(question: NumericQuestion, curve: Sequence[float]) -> float:
    """Where the outcome fell in a curve, from 0 to 1: the middle of its probability."""
    below, here = outcome(question)
    return float((below + here / 2) @ buckets(curve))


def baseline_score(question: NumericQuestion, curve: Sequence[float]) -> float:
    """The spot baseline score that Metaculus gives to a curve."""
    _, here = outcome(question)
    if here[0] or here[-1]:
        even = 0.05
    else:
        open_ends = question.open_lower_bound + question.open_upper_bound
        even = (1 - 0.05 * open_ends) * here.sum() / (question.cdf_size - 1)
    return 100 * math.log(probability(question, curve) / even) / 2


# ------------------------------------------------------------- which questions count


@dataclass(frozen=True)
class Compared:
    """One question of the comparison."""

    post: int
    series: str
    kind: str
    steps: int
    failed_models: int
    without_motor: float  # probability that this forecast gave to the outcome
    with_motor: float
    ranks: dict[str, float]  # by curve, see `rank`
    checked: bool  # the site publishes its own score, and it is the same

    @property
    def d(self) -> float:
        return math.log(self.with_motor / self.without_motor)


@dataclass(frozen=True)
class Season:
    """What the file says, sorted out."""

    tournament: str
    downloaded: datetime
    started: datetime  # the bot's first forecast
    compared: list[Compared]
    left_out: Counter[str]
    before: int  # questions that closed before the bot's first forecast
    others: int  # posts of other types

    @cached_property
    def average(self) -> float:
        return float(np.mean([question.d for question in self.compared]))

    @cached_property
    def interval(self) -> tuple[float, float]:
        return interval([question.d for question in self.compared])


def sort_out(file: dict) -> Season:
    """Reads the file and decides, question by question, which ones take part."""
    downloaded = _moment(file["downloaded"])
    posts = sorted(file["posts"], key=lambda post: post["id"])
    dates = {_close_date(post, file["tournament"]) for post in posts}
    if len(dates) != 1:
        raise ValueError("the posts do not agree on when the tournament closes")
    closed = dates.pop()
    if downloaded < closed:
        raise TooEarly("The tournament has not closed.")
    deadline = closed + WAIT

    numbers = [post for post in posts if _kind(post) in ("numeric", "discrete")]
    sent = [_first_forecast(post) for post in posts if "question" in post]
    started = min((moment for moment in sent if moment), default=None)
    if started is None:
        raise ValueError("the bot has no forecasts in this file")

    compared, left_out, before, waiting = [], Counter(), 0, 0
    unexplained = []
    for post in numbers:
        if _closing(post) < started:
            before += 1
            continue
        try:
            found = _judge(post, deadline)
        except Unexplained:
            unexplained.append(post["id"])
            continue
        if isinstance(found, Compared):
            compared.append(found)
        elif found == UNRESOLVED and downloaded < deadline:
            waiting += 1
        else:
            left_out[found] += 1
    if waiting:
        raise TooEarly(
            f"{waiting} questions that take part have no resolution yet. "
            f"They have until {deadline:%Y-%m-%d}."
        )
    if unexplained:
        raise Unexplained(f"Metaculus has another score for posts {unexplained}.")
    return Season(
        tournament=file["tournament"],
        downloaded=downloaded,
        started=started,
        compared=compared,
        left_out=left_out,
        before=before,
        others=len(posts) - len(numbers),
    )


def _judge(post: dict, deadline: datetime) -> Compared | str:
    """A question of the comparison, or the first reason to leave it out."""
    question = DataOrganizer.get_question_from_post_json(post)
    asked = post["question"]
    mine = asked.get("my_forecasts") or {}
    sent = mine.get("latest") or {}
    end = sent.get("end_time")
    withdrawn = end is not None and end <= _closing(post).timestamp()
    if not sent or withdrawn:
        return NO_FORECAST

    records = [
        (comment, record)
        for comment in sorted(post["comments"], key=lambda c: _moment(c["created_at"]))
        if (record := read(comment["text"])) is not None
    ]
    if not records:
        return NO_PAIR
    comment, record = records[-1]
    if record.motor is None:
        return NO_SERIES
    if isinstance(record.motor, Rejection):
        return f"rule {record.motor.rule}: {record.motor.reason}"

    if comment.get("text_edited_at") is not None:
        return EDITED
    if _moment(comment["created_at"]) > _closing(post):
        return LATE
    try:
        two = record.rebuild(question)
    except (ValueError, TypeError):
        return OTHER_FORECAST
    if not _same(two.with_motor, sent["forecast_values"]):
        return OTHER_FORECAST

    if asked["resolution"] in ("annulled", "ambiguous"):
        return CANCELED
    resolved = asked["resolution"] and _moment(asked["resolution_set_time"])
    if not resolved or resolved > deadline:
        return UNRESOLVED

    if probability(question, two.with_motor) == 0:
        return CANCELED  # beyond a closed limit no forecast can have any probability
    official = (mine.get("score_data") or {}).get("spot_baseline_score")
    if official is not None:
        ours = baseline_score(question, sent["forecast_values"])
        if not math.isclose(ours, official, abs_tol=1e-6):
            raise Unexplained
    curves = {
        "The motor": motor_curve(record.motor, question),
        "Without the motor": two.llm_only,
        "With the motor": two.with_motor,
    }
    return Compared(
        post=post["id"],
        series=record.series,
        kind=str(record.kind),
        steps=record.motor.steps,
        failed_models=sum(fit is None for fit in record.models.values()),
        without_motor=probability(question, two.llm_only),
        with_motor=probability(question, two.with_motor),
        ranks={name: rank(question, curve) for name, curve in curves.items()},
        checked=official is not None,
    )


def _kind(post: dict) -> str | None:
    return post.get("question", {}).get("type")


def _closing(post: dict) -> datetime:
    """When a question closed, or the end of time if it is still open."""
    close = post["question"].get("actual_close_time")
    return _moment(close) if close else datetime.max.replace(tzinfo=UTC)


def _close_date(post: dict, tournament: str) -> datetime:
    for project in post["projects"].get("tournament", []):
        if project["slug"] == tournament:
            return _moment(project["close_date"])
    raise ValueError(f"post {post['id']} is not in {tournament}")


def _first_forecast(post: dict) -> datetime | None:
    history = (post["question"].get("my_forecasts") or {}).get("history") or []
    starts = [forecast["start_time"] for forecast in history]
    return datetime.fromtimestamp(min(starts), UTC) if starts else None


def _moment(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _same(a: Sequence[float], b: Sequence[float]) -> bool:
    """The site keeps 10 decimals, so anything more than rounding is another forecast."""
    return len(a) == len(b) and bool(np.allclose(a, b, rtol=0, atol=1e-9))


# ------------------------------------------------------------------------ the result


def interval(
    values: Sequence[float], series: Sequence[str] | None = None
) -> tuple[float, float]:
    """90% interval of an average, resampling questions or, if given, whole series."""
    names = range(len(values)) if series is None else series
    _, group = np.unique(np.asarray(names), return_inverse=True)
    sums, sizes = np.bincount(group, weights=values), np.bincount(group)
    draws = np.random.default_rng(SEED).integers(0, len(sums), (RESAMPLES, len(sums)))
    averages = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(averages, ENDS)
    return float(low), float(high)


def verdict(season: Season) -> str:
    if len(season.compared) >= FEWEST:
        low, high = season.interval
        if low > 0:
            return "The motor helped."
        if high < 0:
            return "The motor hurt."
    return "This season cannot tell."


def report(season: Season) -> str:
    """The result of the season, in Markdown."""
    compared = season.compared
    lines = [
        "# Did the statistical motor help?",
        "",
        f"Tournament: {season.tournament}. First forecast of the bot: "
        f"{season.started:%Y-%m-%d}. Data downloaded on {season.downloaded:%Y-%m-%d}.",
        "",
        f"**{verdict(season)}** {_result(season)}",
        "",
        "## Questions left out",
        "",
        *_table(["Reason", "Questions"], season.left_out.most_common()),
        "",
        f"In all, {season.left_out.total()} numeric and discrete questions. Another "
        f"{season.before} closed before the bot's first forecast. The tournament has "
        f"{season.others} questions of other types.",
    ]
    if len(compared) < 2:
        return "\n".join(lines) + "\n"
    names = [question.series for question in compared]
    low, high = interval([question.d for question in compared], names)
    checked = sum(question.checked for question in compared)
    lines += [
        "",
        "## Also reported, without conclusions",
        "",
        f"90% interval resampling whole series: {low:+.3f} to {high:+.3f} nats, with "
        f"{len(set(names))} series.",
        "",
        *_table(["Group", "Questions", "Average of d"], _groups(compared)),
        "",
        *_table(["Curve", "Outcome in its 50%", "In its 90%"], _coverage(compared)),
        "",
        "## Check",
        "",
        f"Metaculus publishes its own score for {checked} of the {len(compared)} "
        "forecasts that were sent, and this code gets the same one for all of them.",
    ]
    return "\n".join(lines) + "\n"


def _result(season: Season) -> str:
    if len(season.compared) < 2:
        return f"Questions that took part: {len(season.compared)}."
    low, high = season.interval
    return (
        f"The average of d is {season.average:+.3f} nats per question, with a 90% "
        f"interval from {low:+.3f} to {high:+.3f}. It is worth "
        f"{50 * season.average:+.1f} points of peer score per question. "
        f"Questions that took part: {len(season.compared)}."
    )


def _groups(compared: list[Compared]) -> list[tuple[str, int, str]]:
    groups: dict[str, list[float]] = {}
    for question in sorted(compared, key=lambda q: (q.kind, q.steps)):
        groups.setdefault(f"Series: {question.kind}", []).append(question.d)
    for question in sorted(compared, key=lambda q: q.steps):
        groups.setdefault(f"Steps ahead: {question.steps}", []).append(question.d)
    whole = [question.d for question in compared if not question.failed_models]
    groups["No model failed"] = whole
    return [
        (name, len(values), f"{np.mean(values):+.3f}" if values else "")
        for name, values in groups.items()
    ]


def _coverage(compared: list[Compared]) -> list[tuple[str, str, str]]:
    rows = []
    for name in compared[0].ranks:
        ranks = np.array([question.ranks[name] for question in compared])
        shares = [np.mean(np.abs(ranks - 0.5) <= half) for half in (0.25, 0.45)]
        rows.append((name, *(f"{share:.0%}" for share in shares)))
    return rows


def _table(titles: list[str], rows: Sequence[Sequence]) -> list[str]:
    body = [titles, ["---"] * len(titles), *rows]
    return ["| " + " | ".join(str(cell) for cell in row) + " |" for row in body]
