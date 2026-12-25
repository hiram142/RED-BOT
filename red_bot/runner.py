"""Forecasts one question at a time, so one failure does not stop the rest."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.checks import problems
from red_bot.forecasts import Forecast, fixed_forecast
from red_bot.quiet import describe
from red_bot.rules import QUESTION_TYPES, TEST_AREA, NotAllowed, is_in_test_area
from red_bot.site import Site, active_forecast

COMMENT = (
    "RED-BOT connection test. This forecast is a fixed placeholder that checks the "
    "{type} format. It is not a prediction."
)
LOST = (
    "RED-BOT sent this forecast earlier, but the comment that explained it was lost. "
    "The bot does not forecast a question twice."
)

Maker = Callable[[MetaculusQuestion], Forecast]


@dataclass(frozen=True)
class Result:
    type: str
    post_id: int
    ok: bool
    detail: str
    notes: tuple[str, ...] = ()
    cost: float = 0.0  # in dollars
    unsent: Forecast | None = None  # made, but the site did not keep all of it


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
) -> Result:
    result = Result(question.get_question_type(), question.id_of_post, False, "")
    step = "making the forecast"
    try:
        if not is_in_test_area(question):
            raise NotAllowed("question is not in the bot testing area")
        # A question gets one forecast. Looking first costs nothing, and making a
        # second one would pay the models again.
        if publish and not repeat and active_forecast(question) is not None:
            return _keep(site, result)
        forecast = make(question)
        result = replace(result, notes=forecast.notes, cost=forecast.cost)
        if forecast.payload is None:
            return replace(result, detail="no model gave a forecast to use")
        step = "checking the forecast"
        if found := problems(question, forecast.payload):
            return replace(result, detail=f"invalid: {'; '.join(found)}")
        if not publish:
            return replace(result, ok=True, detail="ready, not sent")
    except Exception as error:  # isolates the question
        return _failed(result, step, error)
    return _send(site, question, forecast, result)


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
) -> tuple[Counter, list[Result]]:
    questions = site.open_questions(TEST_AREA)
    seen = Counter(question.get_question_type() for question in questions)
    chosen = pick(questions, per_type)
    results = [handle(site, question, make, publish, repeat) for question in chosen]
    # The models are already paid, and only this run has their reasoning. So what the
    # site did not keep gets a second try at the end, when a short failure has passed.
    for i, (question, result) in enumerate(zip(chosen, results, strict=True)):
        if result.unsent is not None:
            results[i] = _send(site, question, result.unsent, result, again=True)
    return seen, results
