"""Asks several models about one question. The bot sends the average of what they say.

One run of each model, all at the same time. A model that gives nothing to use is left
out of the average, and the log and the comment say why.
"""

from collections.abc import Sequence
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
from red_bot.models import Budget, Model, Reply, ask
from red_bot.prompts import Unusable, View, read_answer, write_prompt
from red_bot.record import Record, code_version, write
from red_bot.rules import MOST_PER_QUESTION

# The least probability of an outcome, so that one bad misreading cannot cost too much.
# On closed questions of 2025 these limits cost nothing.
LEAST_YES_OR_NO = 0.02
LEAST_OPTION = 0.01

LONGEST = 120_000  # characters of reasoning in a comment. The site takes 150,000


def least(question: MetaculusQuestion, models: Sequence[Model]) -> float:
    """The dollars that the bot needs to ask at least one model."""
    prompt = _prompt(question)
    return min(model.most(prompt) for model in models)


def forecast(
    question: MetaculusQuestion,
    models: Sequence[Model],
    dollars: float = MOST_PER_QUESTION,
) -> Forecast:
    prompt = _prompt(question)
    budget = Budget(dollars)
    with ThreadPoolExecutor(len(models)) as pool:
        replies = list(pool.map(lambda model: ask(model, prompt, budget), models))

    views: dict[str, View] = {}
    for i, (model, reply) in enumerate(zip(models, replies, strict=True)):
        if reply.problem is None:
            try:
                views[model.name] = read_answer(question, reply.text)
            except Unusable as error:
                replies[i] = replace(reply, problem=str(error))
    notes = tuple(_note(m, r) for m, r in zip(models, replies, strict=True))
    cost = sum(reply.cost for reply in replies)
    if not views:
        return Forecast(None, notes=notes, cost=cost)

    if isinstance(question, NumericQuestion):
        fits = {model.name: views.get(model.name) for model in models}
        record = Record(code_version(), fits)
        payload = record.rebuild(question).sent
    else:
        record = None
        payload = _average(question, list(views.values()))
    comment = _comment(models, replies, record)
    return Forecast(payload, comment, notes, cost)


def _prompt(question: MetaculusQuestion) -> str:
    return write_prompt(question, datetime.now(UTC).date())


def _average(question: MetaculusQuestion, views: list[View]) -> Payload:
    if isinstance(question, BinaryQuestion):
        return min(max(fmean(views), LEAST_YES_OR_NO), 1 - LEAST_YES_OR_NO)
    means = {o: fmean(view[o] for view in views) for o in question.options}
    raised = {option: max(p, LEAST_OPTION) for option, p in means.items()}
    total = sum(raised.values())
    return {option: p / total for option, p in raised.items()}


def _note(model: Model, reply: Reply) -> str:
    said = reply.problem or "used"
    return f"{model.name}: {said}, {reply.tokens} tokens, {reply.cost:.4f} dollars"


def _comment(
    models: Sequence[Model], replies: Sequence[Reply], record: Record | None
) -> str:
    """The models' reasoning. The record goes last, because the last one counts."""
    room = LONGEST // len(models)
    used = sum(reply.problem is None for reply in replies)
    parts = [f"This forecast is the average of {used} of {len(models)} AI models."]
    for model, reply in zip(models, replies, strict=True):
        said = reply.text.strip()[-room:]
        if reply.problem is not None:
            said = f"Not used: {reply.problem}."
        parts.append(f"## {model.name}\n\n{said}")
    if record is not None:
        parts.append(write(record))
    return "\n\n".join(parts)
