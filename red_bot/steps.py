"""Each model looks for what it needs on the web, step by step, before it forecasts.

In a step the model reads all that it has so far and says what to search for, or that it
has enough. The bot makes the search, quotes the results under the rest, and asks again.
Each model only sees its own searches, so they can still disagree.

The money. The models go one by one, the cheapest first, because until a model answers
the bot has to keep its worst case aside. Before each step it checks that the worst case
of all that is left still fits: the step, its search, the forecast of this model with
the new results, and the forecasts of the models that wait. If it does not, the model
forecasts with what it has. So no step can leave anyone without a forecast.

For this count a forecast has LEAST_TOKENS. When its turn comes, it gets as many more as
the money allows, up to the limit of the team. That is nearly always all of them, because
the others hardly ever write all that they can.

Nothing here stops a forecast either. If a step or a search fails, the model forecasts
with the cited pages, the news and what it found before. The log says why, and how many
searches there were, but never what they were about.
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from os.path import commonprefix

from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.models import Budget, Model, Reply, ask, bytes_of
from red_bot.prompts import Unusable, read_search, write_prompt, write_step_prompt
from red_bot.quiet import describe
from red_bot.quotes import one_line
from red_bot.research import Study
from red_bot.websearch import LONGEST_WORDS, MOST_BYTES, Look, WebSearch, tell

MOST_STEPS = 3  # searches of one model on one question
STEP_TOKENS = 1_500  # in the answer of a step, with the model's reasoning
EFFORT = "low"  # to say what to search for. To forecast, a model uses its own
LEAST_TOKENS = 6_000  # that a forecast can always have, with the model's reasoning
PATIENCE = 90  # seconds for the answer of a step, with all its tries
MOST_SECONDS = 240  # after this, a model starts no more steps
LAST_PATIENCE = 300  # seconds for a forecast, with all its tries. The others wait

# The most bytes that one search adds to a prompt, with its words and its headings.
GROWTH = MOST_BYTES + 4 * LONGEST_WORDS + 600

MARGIN = 100  # tokens. A text can be split in another way when something follows it
LONGEST_TOKEN = 10  # bytes, on average. With more, the provider's count must be wrong

# Why a model stopped searching.
ENOUGH = "it had enough"
ALL = "it used all its searches"
AGAIN = "it asked for the same again"
NO_MONEY = "there was no money for more"
NO_TIME = "there was no time for more"
STEP_FAILED = "a step failed, {problem}"
FAILED = "the web search failed, {problem}"
FAILED_BEFORE = "the web search had failed before"
BROKEN = "the bot could not understand it"
FRUITLESS = "two searches in a row gave nothing"


@dataclass(frozen=True)
class Answer:
    """What one model did on one question."""

    reply: Reply  # its forecast, or why there is none
    looks: tuple[Look, ...] = ()
    notes: tuple[str, ...] = ()  # about its searches, for the log, which is public
    cost: float = 0.0  # in dollars, with its steps and searches


class Size:
    """The most tokens that a prompt can have for one model.

    No text has more tokens than bytes, but most have about four times fewer. So once the
    provider has said how many tokens a prompt had, the bot counts in bytes only what
    changed since then.
    """

    def __init__(self) -> None:
        self._text, self._tokens = "", 0

    def of(self, prompt: str) -> int:
        same = len(commonprefix([self._text, prompt]))
        most = self._tokens + bytes_of(prompt[same:]) + MARGIN
        return min(most, bytes_of(prompt))

    def learn(self, prompt: str, tokens: int) -> None:
        if tokens * LONGEST_TOKEN >= bytes_of(prompt):
            self._text, self._tokens = prompt, tokens


def one_by_one(
    question: MetaculusQuestion,
    found: Study,
    models: Sequence[Model],
    dollars: float,
    web: WebSearch,
) -> list[Answer]:
    """The answer of each model, in the order that they came."""
    work = _Work(question, found, web)
    prompt = work.prompt([])
    order = sorted(range(len(models)), key=lambda n: models[n].most(prompt))
    answers: dict[int, Answer] = {}
    for place, n in enumerate(order):
        waiting = sum(_least(models[other], prompt) for other in order[place + 1 :])
        mine = dollars - waiting
        if mine < _least(models[n], prompt):  # not everyone fits, so the first ones do
            mine = min(dollars, models[n].most(prompt))
        answers[n] = work.answer(models[n], mine)
        dollars -= answers[n].cost
    return [answers[n] for n in range(len(models))]


class _Work:
    """One question, while the models work on it."""

    def __init__(self, question: MetaculusQuestion, found: Study, web: WebSearch):
        today = datetime.now(UTC).date()
        self._facts = (question, today, found.text, found.news)
        self._web = web
        self._down = False  # the search does not work, so the next models do not try it

    def prompt(self, looks: Sequence[Look]) -> str:
        """What the bot asks a model that is done with its searches."""
        return write_prompt(*self._facts, tell(looks))

    def answer(self, model: Model, dollars: float) -> Answer:
        looks: list[Look] = []
        size = Size()
        spent, why = self._steps(model, dollars, looks, size)
        prompt, left = self.prompt(looks), dollars - spent
        tokens = size.of(prompt)
        longest = _longest(model, tokens, left)
        reply = ask(longest, prompt, Budget(left), LAST_PATIENCE, tokens)
        results = sum(len(look.results) for look in looks)
        did = f"{model.name}: {len(looks)} searches, {results} results, "
        did += f"{spent:.4f} dollars, {why}"
        return Answer(reply, tuple(looks), (did,), spent + reply.cost)

    def _steps(
        self, model: Model, dollars: float, looks: list[Look], size: Size
    ) -> tuple[float, str]:
        """Fills the list of searches. Returns what they cost and why they stopped."""
        if self._down:
            return 0.0, FAILED_BEFORE
        brief = _brief(model)
        end = time.monotonic() + MOST_SECONDS
        spent = 0.0
        while (left := MOST_STEPS - len(looks)) > 0:
            if time.monotonic() > end:
                return spent, NO_TIME
            prompt = write_step_prompt(*self._facts, tell(looks), left)
            tokens = size.of(prompt)
            # The worst case of the forecast stays out of reach. The step and its search
            # can only use the rest, with all their tries.
            keep = _least(model, size.of(self.prompt(looks)) + GROWTH)
            pocket = Budget(dollars - spent - keep)
            if brief.most(tokens) + self._web.most > pocket.left:
                return spent, NO_MONEY
            reply = ask(brief, prompt, pocket, PATIENCE, tokens)
            spent += reply.cost
            size.learn(prompt, reply.read)
            if reply.problem is not None:
                return spent, STEP_FAILED.format(problem=reply.problem)
            try:
                words = one_line(read_search(reply.text), LONGEST_WORDS, end="")
            except Unusable as error:
                return spent, STEP_FAILED.format(problem=error)
            if not words:
                return spent, ENOUGH
            if words.casefold() in {look.words.casefold() for look in looks}:
                return spent, AGAIN
            if self._web.most > pocket.left:  # the step needed several tries
                return spent, NO_MONEY
            look = self._search(words, pocket, looks)
            spent += look.cost
            if look.problem is not None:
                self._down = True
                return spent, FAILED.format(problem=look.problem)
            looks.append(look)
            last = looks[-2:]
            if len(last) == 2 and not any(look.results for look in last):
                self._down = all(look.empty for look in last)
                return spent, FRUITLESS
        return spent, ALL

    def _search(self, words: str, pocket: Budget, looks: Sequence[Look]) -> Look:
        known = {result.url for look in looks for result in look.results}
        try:
            return self._web.search(words, pocket, known)
        except Exception as error:  # the model can still forecast
            problem = f"{BROKEN}, {describe(error)}"
            return Look(words, cost=self._web.most, problem=problem)


def _least(model: Model, prompt: str | int) -> float:
    """The most that a forecast can cost, with the fewest tokens that it can have."""
    return replace(model, tokens=min(model.tokens, LEAST_TOKENS)).most(prompt)


def _longest(model: Model, prompt: int, dollars: float) -> Model:
    """The same model, with the longest forecast that the dollars can pay."""
    if not model.output:  # it is free
        return model
    spare = dollars - model.reading(prompt) - model.fee
    tokens = int(spare * 1e6 / model.output) - 1
    return replace(model, tokens=min(model.tokens, max(tokens, LEAST_TOKENS)))


def _brief(model: Model) -> Model:
    """The same model, for an answer of a few lines."""
    options = dict(model.options)
    if "reasoning" in options:
        options["reasoning"] = {**options["reasoning"], "effort": EFFORT}
    return replace(model, options=options, tokens=STEP_TOKENS)
