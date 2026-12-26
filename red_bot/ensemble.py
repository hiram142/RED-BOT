"""Asks several models about one question. The bot sends the average of what they say.

One run of each model, all at the same time. A model that gives nothing to use is left
out of the average, and the log and the comment say why. If the question has a public
series that passes the rules, the statistical motor joins the average.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from statistics import fmean

from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    NumericQuestion,
)

from red_bot.forecasts import Forecast, Payload
from red_bot.models import Budget, Model, Reply, ask, note
from red_bot.motor import Predictive
from red_bot.prompts import Unusable, View, read_answer, write_prompt
from red_bot.record import Record, code_version, write
from red_bot.research import READ, Study
from red_bot.rules import MOST_PER_QUESTION

# The least probability of an outcome, so that one bad misreading cannot cost too much.
# On closed questions of 2025 these limits cost nothing.
LEAST_YES_OR_NO = 0.02
LEAST_OPTION = 0.01

LONGEST = 120_000  # characters of reasoning in a comment. The site takes 150,000

MOTOR = (
    "One quarter of it comes from a statistical curve, made from the past values of the "
    "public series that the last line names."
)
SOURCES = "Before it asked them, the bot read these pages, which the question cites:\n"

Reader = Callable[[MetaculusQuestion], Study]
Search = Callable[[MetaculusQuestion, Study, Sequence[Model], float], Study]


def nothing(question: MetaculusQuestion) -> Study:
    """For a bot that does not read the sources of its questions."""
    return Study()


def no_news(
    question: MetaculusQuestion, found: Study, models: Sequence[Model], dollars: float
) -> Study:
    """For a bot that does not look for news."""
    return found


def least(
    question: MetaculusQuestion, models: Sequence[Model], study: Reader = nothing
) -> float:
    """The dollars that the bot needs to ask at least one model."""
    prompt = _prompt(question, study(question))
    return min(model.most(prompt) for model in models)


def forecast(
    question: MetaculusQuestion,
    models: Sequence[Model],
    dollars: float = MOST_PER_QUESTION,
    study: Reader = nothing,
    search: Search = no_news,
) -> Forecast:
    found = search(question, study(question), models, dollars)
    prompt = _prompt(question, found)
    budget = Budget(dollars - found.cost)
    with ThreadPoolExecutor(len(models)) as pool:
        replies = list(pool.map(lambda model: ask(model, prompt, budget), models))

    views: dict[str, View] = {}
    for i, (model, reply) in enumerate(zip(models, replies, strict=True)):
        if reply.problem is None:
            try:
                views[model.name] = read_answer(question, reply.text)
            except Unusable as error:
                replies[i] = replace(reply, problem=str(error))
    said = (note(m, r) for m, r in zip(models, replies, strict=True))
    notes = (*found.notes, *said)
    cost = found.cost + sum(reply.cost for reply in replies)
    if not views:
        return Forecast(None, notes=notes, cost=cost)

    if isinstance(question, NumericQuestion):
        fits = {model.name: views.get(model.name) for model in models}
        record = Record(code_version(), fits, found.motor, found.series, found.kind)
        payload = record.rebuild(question).sent
    else:
        record = None
        payload = _average(question, list(views.values()))
    comment = _comment(models, replies, found, record)
    return Forecast(payload, comment, notes, cost)


def _prompt(question: MetaculusQuestion, found: Study) -> str:
    today = datetime.now(UTC).date()
    return write_prompt(question, today, found.text, found.news)


def _average(question: MetaculusQuestion, views: list[View]) -> Payload:
    if isinstance(question, BinaryQuestion):
        return min(max(fmean(views), LEAST_YES_OR_NO), 1 - LEAST_YES_OR_NO)
    means = {o: fmean(view[o] for view in views) for o in question.options}
    raised = {option: max(p, LEAST_OPTION) for option, p in means.items()}
    total = sum(raised.values())
    return {option: p / total for option, p in raised.items()}


def _comment(
    models: Sequence[Model],
    replies: Sequence[Reply],
    found: Study,
    record: Record | None,
) -> str:
    """The models' reasoning. The record goes last, because the last one counts."""
    room = LONGEST // len(models)
    used = sum(reply.problem is None for reply in replies)
    parts = [f"This forecast is the average of {used} of {len(models)} AI models."]
    if isinstance(found.motor, Predictive):
        parts.append(MOTOR)
    if pages := [address for address, result in found.pages if result == READ]:
        parts.append(SOURCES + "".join(f"\n- <{address}>" for address in pages))
    if found.story:
        parts.append(found.story)
    for model, reply in zip(models, replies, strict=True):
        said = reply.text.strip()[-room:]
        if reply.problem is not None:
            said = f"Not used: {reply.problem}."
        parts.append(f"## {model.name}\n\n{said}")
    if record is not None:
        parts.append(write(record))
    return "\n\n".join(parts)
