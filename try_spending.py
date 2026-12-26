"""Tries the notes about money on the real site, without paying anyone.

A program on this same machine plays the part of the AI models. The bot asks it about one
question of the bot testing area, in the same way as it would ask the real ones, and this
checks what the site keeps. At the end the question has no money left for other runs, so
it is one that a normal run does not pick.
"""

import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from red_bot.quiet import describe, hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from forecasting_tools.data_models.questions import BinaryQuestion, MetaculusQuestion

from red_bot import ensemble, models
from red_bot.forecasts import Forecast
from red_bot.models import Model
from red_bot.rules import MOST_PER_QUESTION, TEST_AREA
from red_bot.runner import NOT_ENOUGH, pick, run
from red_bot.site import API_URL, Site
from red_bot.spending import by_run

sys.path.append(str(Path(__file__).parent / "tests"))
from fake_models import KEY, FakeModels

NAME_OF_KEY = "SIMULATED_KEY"  # the real keys are not used, even if they are set
COMMENT = (
    "RED-BOT test of its notes about money. A program on the bot's own machine played the "
    "part of the AI models. So nobody paid the amounts that the notes say, and this "
    "forecast is not a prediction."
)
PUBLISHED = ("published and confirmed", "published on the second try")
CUT = "cut"


class Cut(BaseException):
    """The machine stops in the middle of a run. The bot cannot catch this."""


@dataclass(frozen=True)
class Step:
    name: str
    details: tuple[str, ...]  # what the bot can say of the question
    answers: int  # calls to the models
    noted: float  # dollars on the question, in the notes of all the runs so far
    repeat: bool = True  # forecast although there is a forecast


# Each answer of the simulated models costs one cent.
STEPS = (
    Step("a run notes what it spent", PUBLISHED, 3, 0.03),
    Step("the next one pays nothing", ("already done",), 0, 0.03, repeat=False),
    Step("another one adds its own cost", PUBLISHED, 3, 0.06),
    Step("one that is cut spends all the rest", (CUT,), 3, MOST_PER_QUESTION),
    Step("after that, no run asks the models", (NOT_ENOUGH,), 0, MOST_PER_QUESTION),
)


class OneQuestion(Site):
    """The real site, but the bot only sees one of its questions."""

    only: int | None = None

    def open_questions(self, tournament: str) -> list[MetaculusQuestion]:
        found = super().open_questions(tournament)
        return [q for q in found if self.only in (None, q.id_of_question)]


def spare(site: Site) -> BinaryQuestion | None:
    """The last yes or no question without notes. Never the first one, because a normal
    run picks it."""
    found = site.open_questions(TEST_AREA)
    binary = [question for question in found if isinstance(question, BinaryQuestion)]
    for question in reversed(pick(binary, len(binary))[1:]):
        if not by_run(site.my_comments(question.id_of_post), question.id_of_question):
            return question
    return None


def simulated(url: str) -> list[Model]:
    """The bot's own list, with its prices, but the answers come from this machine."""
    return [
        replace(model, name=f"simulated {n}", url=url, key=NAME_OF_KEY)
        for n, model in enumerate(models.load(), 1)
    ]


def attempt(site: Site, chosen: Sequence[Model], step: Step) -> str:
    """A complete run of the bot. Returns what it says of the question."""

    def make(question: MetaculusQuestion, dollars: float) -> Forecast:
        made = ensemble.forecast(question, chosen, dollars)
        if CUT in step.details:
            raise Cut
        return replace(made, comment=COMMENT)

    least = partial(ensemble.least, models=chosen)
    try:
        _, [result] = run(site, True, 1, step.repeat, make, least)
    except Cut:
        return CUT
    return result.detail


def check(site: OneQuestion, provider: FakeModels) -> int:
    if site.account().get("is_bot") is False:
        print("This token belongs to a person. Use the bot's token.")
        return 2
    question = spare(site)
    if question is None:
        print("There is no yes or no question to spare. Nothing was sent.")
        return 1
    post, number = question.id_of_post, question.id_of_question
    print(f"It uses post {post}, which a normal run does not pick")
    site.only = number
    chosen = simulated(provider.url)
    for step in STEPS:
        before, start = len(provider.asked), time.monotonic()
        detail = attempt(site, chosen, step)
        answers = len(provider.asked) - before
        noted = round(sum(by_run(site.my_comments(post), number).values()), 6)
        seconds = time.monotonic() - start
        ok = detail in step.details and (answers, noted) == (step.answers, step.noted)
        print(f"  {'ok  ' if ok else 'FAIL'}  {step.name} ({seconds:.0f} seconds)")
        print(f"        {detail}; {answers} answers; {noted:.4f} dollars noted")
        if not ok:
            print("This step did not go as it should. The rest was not tried.")
            return 1
    print("The notes about money work on the real site")
    return 0


def main(base_url: str = API_URL, pause: float = 3.5) -> int:
    token = os.environ.get("METACULUS_TOKEN", "").strip()
    if not token:
        print("METACULUS_TOKEN is not set. Nothing was done.")
        return 2
    hidden = hide_library_messages()
    print("RED-BOT: test of the notes about money, bot testing area only")
    print("The AI models are simulated on this machine, so nobody can charge anything")
    os.environ[NAME_OF_KEY] = KEY
    provider = FakeModels()
    try:
        return check(OneQuestion(token, base_url, pause), provider)
    except Exception as error:
        print("The test stopped:", describe(error))
        return 1
    finally:
        provider.close()
        for note in hidden.own:
            print(f"  note  {note}")


if __name__ == "__main__":
    sys.exit(main())
