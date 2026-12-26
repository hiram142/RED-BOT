"""Looks for news about a question, in two rounds.

The first search covers the last two days, with the title of the question. Then a model,
the guide, reads all that the bot has so far and chooses the words of a second search, in
the news of the last five months. The guide is paid with the money of the question, but
only with the part that the models that forecast cannot need.

Nothing here stops a forecast. If something fails, the bot goes on with what it has. The
log says why, without a word of the searches or the articles, because it is public.
"""

from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime
from itertools import zip_longest

from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.asknews import (
    ARCHIVE,
    LONGEST_WORDS,
    RECENT,
    Article,
    AskNews,
    NoNews,
)
from red_bot.models import Budget, Model, ask, note
from red_bot.prompts import (
    Unusable,
    full_title,
    read_words,
    write_guide_prompt,
    write_prompt,
)
from red_bot.quiet import describe
from red_bot.research import Study

LEAST_NEWS = 2_000  # bytes. If they do not fit in the prompt, the bot does not search
MOST_NEWS = 8_000  # bytes that the models that forecast get
MOST_FOR_GUIDE = 3_000  # bytes that the guide gets
PATIENCE = 120  # seconds for the guide, with all its tries

NO_ROOM = "news: there is no money left to read them"
BROKEN = "the bot could not understand it"

FIRST = "It also looked for news of the last two days, with the title of the question."
SECOND = "Then it looked in the news of the last five months, with {words}."
CHOSEN = 'these words, which another call to an AI model chose: "{words}"'
SHOWN = "The models read these articles:\n"


def look(
    question: MetaculusQuestion,
    found: Study,
    models: Sequence[Model],
    dollars: float,
    service: AskNews,
    guide: Model | None = None,
) -> Study:
    """What the bot knows about a question, with the news and what they cost."""
    left = _spare(question, found, models, dollars)
    if left < 0:
        return replace(found, notes=(*found.notes, NO_ROOM))
    before = service.credits
    title = full_title(question)
    recent, problem = _search(service, title, RECENT)
    if problem:  # the second search would fail too, and the guide costs money
        return replace(found, notes=(*found.notes, f"news: {problem}"))

    words, cost, notes = None, 0.0, list(found.notes)
    if guide is not None:
        words, cost, said = _ask(guide, question, found, recent, left)
        notes.append(said)
    older, problem = _search(service, words or title, ARCHIVE)
    if problem:
        notes.append(f"news: the second search failed, {problem}")

    # What the guide did not spend is more room for the news.
    byte = sum(model.reading(" ") for model in models)
    more = int((left - cost) / byte) - 1 if byte else MOST_NEWS
    text, shown = digest([recent, older], min(MOST_NEWS, LEAST_NEWS + more))
    notes.append(
        f"news: {len(recent)} recent and {len(older)} older articles, "
        f"{len(shown)} shown, {service.credits - before} credits"
    )
    story = _story(words, not problem, shown)
    told = _tell(text, nothing=not (recent or older or problem))
    return replace(found, news=told, story=story, cost=cost, notes=tuple(notes))


def _tell(text: str, nothing: bool) -> str | None:
    """The news for a prompt. An empty text would say that the bot found nothing, so if
    that is not known it is None, and the prompt does not mention the news."""
    return text if text or nothing else None


def _story(words: str | None, twice: bool, shown: list[Article]) -> str:
    """How the bot looked for news, for its comment on the question."""
    parts = [FIRST]
    if twice:
        chosen = CHOSEN.format(words=words) if words else "the title again"
        parts.append(SECOND.format(words=chosen))
    if shown:
        links = "".join(f"\n- <{article.url}>" for article in shown)
        parts.append(SHOWN + links)
    return " ".join(parts)


def _spare(
    question: MetaculusQuestion, found: Study, models: Sequence[Model], dollars: float
) -> float:
    """The money that nobody can need, if every model reads some news."""
    today = datetime.now(UTC).date()
    prompt = write_prompt(question, today, found.text, "x" * LEAST_NEWS)
    return dollars - sum(model.most(prompt) for model in models)


def _search(service: AskNews, words: str, hours: int) -> tuple[list[Article], str]:
    """The articles, and what went wrong if there are none."""
    try:
        return service.search(words, hours), ""
    except NoNews as reason:
        return [], str(reason)
    except Exception as error:  # the models can still answer
        return [], f"{BROKEN}, {describe(error)}"


def _ask(
    guide: Model,
    question: MetaculusQuestion,
    found: Study,
    recent: list[Article],
    dollars: float,
) -> tuple[str | None, float, str]:
    """The words that the guide chose, if any, what it cost and a line for the log."""
    text, _ = digest([recent], MOST_FOR_GUIDE)
    told, today = _tell(text, nothing=not recent), datetime.now(UTC).date()
    prompt = write_guide_prompt(question, today, found.text, told)
    reply, words = ask(guide, prompt, Budget(dollars), PATIENCE), None
    if reply.problem is None:
        try:
            # The comment has to show the same words that the search gets.
            words = read_words(reply.text)[:LONGEST_WORDS].strip()
        except Unusable as error:
            reply = replace(reply, problem=str(error))
    return words, reply.cost, note(guide, reply)


def digest(
    searches: Sequence[Sequence[Article]], most: int
) -> tuple[str, list[Article]]:
    """The best articles of each search, by turns, in some bytes at most.

    Every line is a quote that starts with ">", so an article cannot pass for the rest
    of the prompt. The newest ones go first.
    """
    chosen: list[Article] = []
    seen: set[str] = set()
    for article in (a for turn in zip_longest(*searches) for a in turn if a):
        names = {article.url, article.title.casefold()}
        size = len(_quote(article).encode()) + len("\n>\n")
        if not names & seen and size <= most:
            chosen.append(article)
            most -= size
        seen |= names
    chosen.sort(key=lambda article: article.day, reverse=True)
    return "\n>\n".join(map(_quote, chosen)), chosen


def _quote(article: Article) -> str:
    return f"> {article.day} | {article.source} | {article.title}\n> {article.text}"
