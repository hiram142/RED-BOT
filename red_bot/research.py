"""What the bot finds out about a question before it asks the models.

It opens the pages that the rules of the question cite, because they decide the answer.
From them it takes a short text for the models and, if a table has it, the series for
the statistical motor. It asks no AI model and needs no key.

A page can say anything and fail in any way, so nothing here stops a forecast. A page
that fails is left out, and the log says why, without its address or its text.
"""

import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from html import unescape
from math import log
from urllib.parse import urlsplit

from forecasting_tools.data_models.questions import MetaculusQuestion, NumericQuestion

from red_bot.motor import Kind, Predictive, Rejection, evaluate, run_motor
from red_bot.pages import Document, Table, read, words
from red_bot.quiet import describe
from red_bot.record import series_name
from red_bot.series import Source, dates_of, find
from red_bot.web import Unread, Web

OWN = "metaculus.com"  # the site of the questions needs a key, and is never a source
LONGEST_LINK = 2_000  # characters

MOST_PAGES = 5  # of one question
MOST_SECONDS = 60  # after this, the bot opens no more pages for a question
MOST_TEXT = 8_000  # bytes that the models get. It sets the worst cost of a question
LEAST_TEXT = 200  # characters. With less than this, a page needs a browser

PIECE = 500  # characters of a page that go together
MOST_ROWS, WIDEST_ROW, LONGEST_TABLE = 12, 12, 1_500  # rows, cells and characters
WORTH = 0.25  # the least score of a piece, against the best one of its page

DATES = frozenset(
    "january february march april may june july august september october november "
    "december monday tuesday wednesday thursday friday saturday sunday".split()
)

READ = "read"
EMPTY = "it is almost empty without a browser"
NO_TIME = "there was no time left"
BROKEN = "the bot could not understand it"


@dataclass(frozen=True)
class Study:
    text: str = ""  # for the models
    pages: tuple[tuple[str, str], ...] = ()  # each address, and READ or why it was not
    notes: tuple[str, ...] = ()  # lines for the run's log, which is public
    # What the motor says. None if there is no series.
    motor: Predictive | Rejection | None = None
    series: str | None = None
    kind: Kind | None = None


@dataclass(frozen=True)
class _Opened:
    cited: str  # its address in the question
    url: str  # where it was in the end
    document: Document


def reader(web: Web) -> Callable[[MetaculusQuestion], Study]:
    """Studies each question only once, because a run looks at the result twice."""
    done: dict[int, Study] = {}

    def once(question: MetaculusQuestion) -> Study:
        number = question.id_of_question
        if number not in done:
            done[number] = study(question, web, datetime.now(UTC).date())
        return done[number]

    return once


def study(question: MetaculusQuestion, web: Web, today: date) -> Study:
    found = Study()
    try:
        opened, results = _open(links(question)[:MOST_PAGES], web)
        found = Study(pages=tuple(results.items()), notes=(_summary(results),))
        found = replace(found, text=_text(opened, question))
        if isinstance(question, NumericQuestion):
            found = _add_series(found, question, opened, today)
    except Exception as error:  # the models can still answer
        note = f"sources: {BROKEN}, {describe(error)}"
        found = replace(found, notes=(*found.notes, note))
    return found


def _summary(results: dict[str, str]) -> str:
    problems = [result for result in results.values() if result != READ]
    why = f" ({'; '.join(dict.fromkeys(problems))})" if problems else ""
    return f"sources: {len(results) - len(problems)} of {len(results)} read{why}"


def _open(cited: list[str], web: Web) -> tuple[list[_Opened], dict[str, str]]:
    """The pages that the bot could read, and what happened with each address."""
    start = time.monotonic()
    opened: dict[str, _Opened] = {}
    results = {}
    for link in cited:
        try:
            if time.monotonic() - start > MOST_SECONDS:
                raise Unread(NO_TIME)
            page = web.read(link)
            document = read(page)
            texts = [block for block in document.blocks if isinstance(block, str)]
            if sum(map(len, texts)) < LEAST_TEXT and not document.tables():
                raise Unread(EMPTY)
            # Two addresses can lead to the same page.
            opened.setdefault(page.url, _Opened(link, page.url, document))
            results[link] = READ
        except Unread as reason:
            results[link] = str(reason)
        except Exception as error:
            results[link] = f"{BROKEN}, {describe(error)}"
    return list(opened.values()), results


def _add_series(
    found: Study, question: NumericQuestion, opened: list[_Opened], today: date
) -> Study:
    sources = [Source(p.url, p.document.title, p.document.tables()) for p in opened]
    result = find(question, sources, today)
    if isinstance(result, str):
        return replace(found, notes=(*found.notes, f"series: none, {result}"))
    series, target = result.series, result.target
    motor = evaluate(series, target, question)
    curve = run_motor(series, target, question)
    note = "series: found"
    if isinstance(curve, Rejection):
        motor = curve
        note = f"series: left out by rule {motor.rule}, {motor.reason}"
    return replace(
        found,
        notes=(*found.notes, note),
        motor=motor,
        series=series_name(series.source, series.unit),
        kind=series.kind,
    )


# ------------------------------------------------------------------------- addresses


def links(question: MetaculusQuestion) -> list[str]:
    """The web addresses in the rules of a question, in the order they appear."""
    found = [link for text in _rules(question) for link in _links(text)]
    return [link for link in dict.fromkeys(found) if _is_source(link)]


def _rules(question: MetaculusQuestion) -> list[str]:
    return [question.resolution_criteria or "", question.fine_print or ""]


def _is_source(link: str) -> bool:
    try:
        host = urlsplit(link).hostname
    except ValueError:  # it is not an address
        return False
    own = f".{host}".endswith(f".{OWN}")
    return bool(host) and not own and len(link) <= LONGEST_LINK


def _links(text: str) -> list[str]:
    text = re.sub(r"\\([\W_])", r"\1", text)  # Markdown writes a_b as a\_b
    found = []
    for start in re.finditer(r"https?://", text):
        rest = re.match(r"[^\s<>\"`]*", text[start.end() :])[0]
        link = start[0] + _until_it_closes(rest)
        found.append(unescape(link).rstrip(".,;:!?*'_"))
    return found


def _until_it_closes(text: str) -> str:
    """An address inside brackets ends where they close, unless they opened in it."""
    open_ = []
    for place, letter in enumerate(text):
        if letter in "([":
            open_.append(letter)
        elif letter in ")]":
            if not open_:
                return text[:place]
            open_.pop()
    return text


# ------------------------------------------------------------- the text for the models


def _text(opened: list[_Opened], question: MetaculusQuestion) -> str:
    """The parts of each page that have to do with the question.

    Every line is a quote that starts with ">", so a page cannot pass for the rest of
    the prompt.
    """
    parts, left = [], MOST_TEXT
    for place, page in enumerate(opened):
        heading = f"Page: {page.cited}\n"
        if absent := missing(page.document, question):
            heading += f"What we could read of it never says: {', '.join(absent)}\n"
        room = left // (len(opened) - place) - len(heading.encode()) - 3
        if chosen := excerpt(page.document, question, room):
            parts.append(f"{heading}\n{chosen}")
            left -= len(parts[-1].encode()) + 2
    return "\n\n".join(parts)


def missing(document: Document, question: MetaculusQuestion) -> list[str]:
    """The names in the title of a question that a page never says. If the question is
    whether someone will join a list, this is the answer until now."""
    # The first word has a capital letter for another reason.
    names = re.findall(r"\b[A-Z][\w&-]*\w", _title(question)[1:])
    texts = [document.title]
    for block in document.blocks:
        texts += [block] if isinstance(block, str) else map(" ".join, block.rows)
    said = " ".join(texts).lower()
    return [
        name
        for name in dict.fromkeys(names)
        if name.lower() not in said and name.lower() not in DATES
    ]


def _title(question: MetaculusQuestion) -> str:
    return f"{question.question_text} {question.group_question_option or ''}"


def excerpt(document: Document, question: MetaculusQuestion, most: int) -> str:
    """The title of a page and its best parts, in their order, in some bytes at most."""
    title = words(_title(question))
    rules = title.union(*(words(text) for text in _rules(question)))
    pieces = _pieces(document, rules)
    found = [words(piece) & rules for piece in pieces]
    # A word that is everywhere on the page does not help to choose.
    times = Counter(word for piece in found for word in piece)
    scores = [
        sum((1 + (w in title)) * log(1 + len(pieces) / times[w]) for w in piece)
        for piece in found
    ]
    order = sorted(range(len(pieces)), key=scores.__getitem__, reverse=True)
    good = [p for p in order if scores[p] >= WORTH * scores[order[0]] > 0]
    quotes = [re.sub("^", "> ", piece, flags=re.MULTILINE) for piece in pieces]
    chosen: list[int] = []
    after = [place + 1 for place in good]  # such as the list that follows a heading
    for place in dict.fromkeys([0, *good, *after]):
        if place == len(quotes):
            continue
        size = len(quotes[place].encode()) + len("\n> [...]\n")
        if size <= most:
            chosen.append(place)
            most -= size
    lines = []
    for place in sorted(chosen):
        if place and place - 1 not in chosen:
            lines.append("> [...]")
        lines.append(quotes[place])
    return "\n".join(lines)


def _pieces(document: Document, wanted: set[str]) -> list[str]:
    """A page in pieces of a few lines. The first one is its title, and each table is
    another one, with its best rows."""
    pieces = [document.title or "(It has no title.)"]
    fits = False  # whether the last piece can take more lines
    for block in document.blocks:
        if isinstance(block, Table):
            pieces.append(_rows(block, wanted))
            fits = False
            continue
        for part in re.findall(rf".{{1,{PIECE}}}(?:\s|$)|.{{{PIECE}}}", block):
            if fits and len(pieces[-1]) + len(part) < PIECE:
                pieces[-1] += f"\n{part.strip()}"
            else:
                pieces.append(part.strip())
                fits = True
    return pieces


def _rows(table: Table, wanted: set[str]) -> str:
    """A table as text: its most recent rows or, if it has no dates, the ones that name
    more of the wanted words."""
    rows = table.rows[table.header :]
    if dated := dates_of(table):
        value = [day or date.min for day in dated[2]]
    else:
        value = [len(words(" ".join(row)) & wanted) for row in rows]
    best = sorted(range(len(rows)), key=value.__getitem__, reverse=True)[:MOST_ROWS]
    lines = [table.title, _line(table.names())]
    lines += [_line(rows[place]) for place in sorted(best)]
    return "\n".join(filter(None, lines))[:LONGEST_TABLE]


def _line(cells) -> str:
    text = " | ".join(cell[:60] for cell in cells[:WIDEST_ROW])
    return text if any(cells) else ""
