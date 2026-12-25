"""Forecasts one question at a time, so one failure does not stop the rest."""

from collections import Counter
from dataclasses import dataclass

from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.checks import problems
from red_bot.forecasts import fixed_forecast
from red_bot.quiet import describe
from red_bot.rules import QUESTION_TYPES, TEST_AREA, NotAllowed, is_in_test_area
from red_bot.site import Site

COMMENT = (
    "RED-BOT connection test. This forecast is a fixed placeholder that checks the "
    "{type} format. It is not a prediction."
)


@dataclass
class Result:
    type: str
    post_id: int
    ok: bool
    detail: str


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
    site: Site, question: MetaculusQuestion, publish: bool, repeat: bool = False
) -> Result:
    kind = question.get_question_type()
    post = question.id_of_post
    step = "building the forecast"
    try:
        if not is_in_test_area(question):
            raise NotAllowed("question is not in the bot testing area")
        payload = fixed_forecast(question)
        step = "checking the forecast"
        if found := problems(question, payload):
            return Result(kind, post, False, f"invalid: {'; '.join(found)}")
        if not publish:
            return Result(kind, post, True, "ready, not sent")

        # Done means forecast and comment: a prize needs both. Only what is missing
        # is sent, so a lost comment does not cost a second forecast.
        step = "looking for earlier work"
        kept = not repeat and site.has_my_forecast(question, payload, read_again=False)
        if kept and site.has_my_comment(post):
            return Result(kind, post, True, "already done")

        if not kept:  # the forecast goes first, so that the comment can show it
            step = "sending the forecast"
            site.send_forecast(question, payload)
        step = "sending the comment"
        site.post_question_comment(post, COMMENT.format(type=kind.replace("_", " ")))

        step = "confirming"
        if not site.has_my_forecast(question, payload):
            return Result(kind, post, False, "the site did not store the forecast")
        if not site.has_my_comment(post):
            return Result(kind, post, False, "the site did not store the comment")
        done = "comment repaired" if kept else "published"
        return Result(kind, post, True, f"{done} and confirmed")
    except Exception as error:  # isolates the question; the text stays private
        return Result(kind, post, False, f"failed while {step}: {describe(error)}")


def run(
    site: Site, publish: bool, per_type: int = 1, repeat: bool = False
) -> tuple[Counter, list[Result]]:
    questions = site.open_questions(TEST_AREA)
    seen = Counter(question.get_question_type() for question in questions)
    chosen = pick(questions, per_type)
    return seen, [handle(site, question, publish, repeat) for question in chosen]
