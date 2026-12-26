"""Asks several models about one question. The bot sends the average of what they say.

One forecast of each model. If the bot can search the web, each one first looks for what
it needs, and they go one by one. If not, they all work at the same time. A model that
gives nothing to use is left out of the average, and the log and the comment say why. If
the question has a public series that passes the rules, the statistical motor joins the
average.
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
from red_bot.models import Budget, Model, ask, note
from red_bot.motor import Predictive
from red_bot.prompts import Unusable, View, read_answer, write_prompt
from red_bot.record import Record, code_version, write
from red_bot.research import READ, Study
from red_bot.rules import MOST_PER_QUESTION
from red_bot.steps import Answer, one_by_one
from red_bot.websearch import NOTHING, Look, WebSearch

# The least probability of an outcome, so that one bad misreading cannot cost too much.
# On closed questions of 2025 these limits cost nothing.
LEAST_YES_OR_NO = 0.02
LEAST_OPTION = 0.01

LONGEST = 100_000  # characters of reasoning in a comment. The site takes 150,000

MOTOR = (
    "One quarter of it comes from a statistical curve, made from the past values of the "
    "public series that the last line names."
)
SOURCES = "Before it asked them, the bot read these pages, which the question cites:\n"
SEARCHED = "Before it answered, it searched the web for:\n"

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
    web: WebSearch | None = None,
) -> Forecast:
    found = search(question, study(question), models, dollars)
    if web is None:
        answers = _together(question, found, models, dollars - found.cost)
    else:
        answers = one_by_one(question, found, models, dollars - found.cost, web)

    views: dict[str, View] = {}
    for i, (model, answer) in enumerate(zip(models, answers, strict=True)):
        if answer.reply.problem is None:
            try:
                views[model.name] = read_answer(question, answer.reply.text)
            except Unusable as error:
                failed = replace(answer.reply, problem=str(error))
                answers[i] = replace(answer, reply=failed)
    notes = found.notes
    for model, answer in zip(models, answers, strict=True):
        notes += (*answer.notes, note(model, answer.reply))
    cost = found.cost + sum(answer.cost for answer in answers)
    if not views:
        return Forecast(None, notes=notes, cost=cost)

    if isinstance(question, NumericQuestion):
        fits = {model.name: views.get(model.name) for model in models}
        record = Record(code_version(), fits, found.motor, found.series, found.kind)
        payload = record.rebuild(question).sent
    else:
        record = None
        payload = _average(question, list(views.values()))
    comment = _comment(models, answers, found, record)
    return Forecast(payload, comment, notes, cost)


def _together(
    question: MetaculusQuestion, found: Study, models: Sequence[Model], dollars: float
) -> list[Answer]:
    """All the models at the same time, with what the bot found."""
    prompt, budget = _prompt(question, found), Budget(dollars)
    with ThreadPoolExecutor(len(models)) as pool:
        replies = pool.map(lambda model: ask(model, prompt, budget), models)
        return [Answer(reply, cost=reply.cost) for reply in replies]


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
    answers: Sequence[Answer],
    found: Study,
    record: Record | None,
) -> str:
    """The models' reasoning. The record goes last, because the last one counts."""
    room = LONGEST // len(models)
    used = sum(answer.reply.problem is None for answer in answers)
    parts = [f"This forecast is the average of {used} of {len(models)} AI models."]
    if isinstance(found.motor, Predictive):
        parts.append(MOTOR)
    if pages := [address for address, result in found.pages if result == READ]:
        parts.append(SOURCES + "".join(f"\n- <{address}>" for address in pages))
    if found.story:
        parts.append(found.story)
    for model, answer in zip(models, answers, strict=True):
        parts.append(f"## {model.name}")
        if answer.looks:
            parts.append(SEARCHED + "".join(map(_searched, answer.looks)))
        said = answer.reply.text.strip()[-room:]
        if answer.reply.problem is not None:
            said = f"Not used: {answer.reply.problem}."
        parts.append(said)
    if record is not None:
        parts.append(write(record))
    return "\n\n".join(parts)


def _searched(look: Look) -> str:
    links = " ".join(f"<{result.url}>" for result in look.results)
    return f'\n- "{look.words}": {links or NOTHING}'
