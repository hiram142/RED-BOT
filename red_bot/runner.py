"""Forecasts one question at a time, so one failure does not stop the rest."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from uuid import uuid4

from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.checks import problems
from red_bot.forecasts import Forecast, fixed_forecast
from red_bot.quiet import describe
from red_bot.rules import (
    MOST_PER_QUESTION,
    MOST_TRIES,
    QUESTION_TYPES,
    TEST_AREA,
    NotAllowed,
    is_in_test_area,
)
from red_bot.site import Site, active_forecast
from red_bot.spending import Spending, by_run, write

COMMENT = (
    "RED-BOT connection test. This forecast is a fixed placeholder that checks the "
    "{type} format. It is not a prediction."
)
LOST = (
    "RED-BOT sent this forecast earlier, but the comment that explained it was lost. "
    "The bot does not forecast a question twice."
)

NOT_ENOUGH = "not enough money left to ask a model"
TRIED = f"{MOST_TRIES} runs already tried it"
TAKEN = "another run took it"
NOT_STORED = "the site did not store the spending note"

logger = logging.getLogger(__name__)
Maker = Callable[..., Forecast]


class Refused(Exception):
    """The bot must not pay for this question now. The reason is safe to publish."""


@dataclass(frozen=True)
class Result:
    type: str
    post_id: int
    ok: bool
    detail: str
    notes: tuple[str, ...] = ()
    cost: float = 0.0  # in dollars
    unsent: Forecast | None = None  # made, but the site did not keep all of it
    spending: Spending | None = None  # kept aside, until the bot notes the real cost


def fixed(question: MetaculusQuestion) -> Forecast:
    """The placeholder of phase 1."""
    kind = question.get_question_type().replace("_", " ")
    return Forecast(fixed_forecast(question), COMMENT.format(type=kind))


def pick(questions: list[MetaculusQuestion], per_type: int) -> list[MetaculusQuestion]:
    """The first questions of each type, in an order that repeats between runs."""
    ordered = sorted(questions, key=lambda q: (q.id_of_post, q.id_of_question))
    taken: Counter[str] = Counter()
    chosen = []
    for question in ordered:
        kind = question.get_question_type()
        if kind in QUESTION_TYPES and taken[kind] < per_type:
            taken[kind] += 1
            chosen.append(question)
    return sorted(chosen, key=lambda q: QUESTION_TYPES.index(q.get_question_type()))


def handle(
    site: Site,
    question: MetaculusQuestion,
    make: Maker,
    publish: bool,
    repeat: bool = False,
    least: Callable[[MetaculusQuestion], float] | None = None,
) -> Result:
    """One question, from the first look to the last check.

    `least` says how many dollars the bot needs to start. Without it, a forecast costs
    nothing. A run that does not publish leaves nothing on the site, not even notes.
    """
    result = Result(question.get_question_type(), question.id_of_post, False, "")
    step = "making the forecast"
    try:
        if not is_in_test_area(question):
            raise NotAllowed("question is not in the bot testing area")
        # A question gets one forecast. Looking first costs nothing, and making a
        # second one would pay the models again.
        if publish and not repeat and active_forecast(question) is not None:
            return _keep(site, result)
        spending = None
        if publish and least is not None:
            step = "setting the money aside"
            spending = _set_aside(site, question, least, repeat)
            make = partial(make, dollars=spending.dollars)
            step = "making the forecast"
        forecast = make(question)
        # If the line above fails, nobody knows the cost, and all of the money counts.
        notes = forecast.notes
        if spending is not None and spending.dollars < MOST_PER_QUESTION:
            notes = (f"earlier runs left {spending.dollars:.4f} dollars", *notes)
        result = replace(result, notes=notes, cost=forecast.cost, spending=spending)
        if forecast.payload is None:
            return replace(result, detail="no model gave a forecast to use")
        step = "checking the forecast"
        if found := problems(question, forecast.payload):
            return replace(result, detail=f"invalid: {'; '.join(found)}")
        if not publish:
            return replace(result, ok=True, detail="ready, not sent")
    except Refused as reason:
        return replace(result, detail=str(reason))
    except Exception as error:  # isolates the question
        return _failed(result, step, error)
    return _send(site, question, forecast, result)


def _set_aside(
    site: Site,
    question: MetaculusQuestion,
    least: Callable[[MetaculusQuestion], float],
    repeat: bool,
) -> Spending:
    """Notes on the site that this run can spend all the money left for a question.

    Nothing is paid until the site has the note. So a run that is cut cannot forget
    what it spent, and two runs at the same time cannot pay for the same question.
    """
    post, number = question.id_of_post, question.id_of_question
    earlier = by_run(site.my_comments(post), number)
    left = round(MOST_PER_QUESTION - sum(earlier.values()), 6)
    if len(earlier) >= MOST_TRIES:
        raise Refused(TRIED)
    if left <= 0:
        raise Refused(NOT_ENOUGH)
    # The list of questions may be old, and another run may have finished since then.
    if earlier and not repeat and site.my_forecast(question) is not None:
        raise Refused(TAKEN)
    # To know the least, the bot reads the sources of the question, so this goes last.
    if left < least(question):
        raise Refused(NOT_ENOUGH)

    mine = Spending(number, run=uuid4().hex[:8], dollars=left, done=False)
    try:
        site.post_question_comment(post, write(mine), included_forecast=False)
        new = by_run(site.my_comments(post), number).keys() - earlier.keys()
        if mine.run not in new:
            raise Refused(NOT_STORED)
        if len(new) > 1:
            raise Refused(TAKEN)
    except Exception:
        _settle(site, post, mine, 0.0)  # no model was asked
        raise
    return mine


def _settle(site: Site, post_id: int, spending: Spending, cost: float) -> None:
    """Notes what a question really cost. Until then, all that was kept aside counts."""
    final = replace(spending, dollars=round(cost, 6), done=True)
    try:
        site.post_question_comment(post_id, write(final), included_forecast=False)
    except Exception as error:  # the next run will have less money, and nothing else
        logger.warning(
            "the cost of post %s was not noted: %s", post_id, describe(error)
        )


def _keep(site: Site, result: Result) -> Result:
    """Leaves an earlier forecast as it is. A prize needs a comment on every forecast,
    so if the comment was lost, a short one says it."""
    step = "looking for the comment"
    try:
        if site.has_my_comment(result.post_id):
            return replace(result, ok=True, detail="already done")
        step = "sending the comment"
        site.post_question_comment(result.post_id, LOST)
        step = "confirming"
        if not site.has_my_comment(result.post_id):
            return replace(result, detail="the site did not store the comment")
        return replace(result, ok=True, detail="comment repaired and confirmed")
    except Exception as error:
        return _failed(result, step, error)


def _send(
    site: Site,
    question: MetaculusQuestion,
    forecast: Forecast,
    result: Result,
    again: bool = False,
) -> Result:
    """Sends a forecast and its comment, and reads both back.

    With again=True, it sends only what the site does not have.
    """
    result = replace(result, unsent=forecast)
    step = "sending the forecast"  # it goes first, so that the comment can show it
    try:
        if not (again and site.has_my_forecast(question, forecast.payload)):
            site.send_forecast(question, forecast.payload)
        step = "sending the comment"
        if not (again and site.has_my_comment(result.post_id)):
            site.post_question_comment(result.post_id, forecast.comment)
        step = "confirming"
        if not site.has_my_forecast(question, forecast.payload):
            return replace(result, detail="the site did not store the forecast")
        if not site.has_my_comment(result.post_id):
            return replace(result, detail="the site did not store the comment")
        detail = "published on the second try" if again else "published and confirmed"
        return replace(result, ok=True, detail=detail, unsent=None)
    except Exception as error:
        return _failed(result, step, error)


def _failed(result: Result, step: str, error: Exception) -> Result:
    """The text of the error stays private, because run logs are public."""
    return replace(result, detail=f"failed while {step}: {describe(error)}")


def run(
    site: Site,
    publish: bool,
    per_type: int = 1,
    repeat: bool = False,
    make: Maker = fixed,
    least: Callable[[MetaculusQuestion], float] | None = None,
) -> tuple[Counter, list[Result]]:
    questions = site.open_questions(TEST_AREA)
    seen = Counter(question.get_question_type() for question in questions)
    chosen = pick(questions, per_type)
    results = []
    for question in chosen:
        result = handle(site, question, make, publish, repeat, least)
        if result.spending is not None and result.unsent is None:
            _settle(site, result.post_id, result.spending, result.cost)
        results.append(result)
    # The models are already paid, and only this run has their reasoning. So what the
    # site did not keep gets a second try at the end, when a short failure has passed.
    for i, (question, result) in enumerate(zip(chosen, results, strict=True)):
        if result.unsent is not None:
            results[i] = _send(site, question, result.unsent, result, again=True)
            if result.spending is not None:
                _settle(site, result.post_id, result.spending, result.cost)
    return seen, results
