"""Finds the series that a question asks about, in the tables of an approved source.

It never guesses. A question can ask for something that is not one value of a series, a
date can be read in two ways, two columns can look right, and a table can be about a
similar thing or have another unit. Then there is no series, and the reason is a fixed
phrase, safe for a public log.
"""

import re
from calendar import monthrange
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from itertools import pairwise
from statistics import median

from forecasting_tools.data_models.questions import NumericQuestion

from red_bot.motor import VALUES, Kind, Series
from red_bot.pages import Table, words

OTHER = "the question asks for something else than one value of a series"
NO_TABLE = "no table has 13 values with their dates"
NO_DATE = "the question's date does not fit the dates of any table"
SEVERAL = "more than one column could be the right one"
UNRELATED = "no table is clearly about the question"
OTHER_UNIT = "the table has another unit"
REASONS = (OTHER, NO_TABLE, NO_DATE, SEVERAL, UNRELATED, OTHER_UNIT)

# Words of a title that ask for something else than one value of a series: the highest
# or the lowest one, a change, a difference, what piles up until a date, or the value of
# another day, such as the one after it.
NOT_ONE_VALUE = re.compile(
    r"\b(highest|lowest|maximum|minimum|max|min|peak|record|range|chang\w+|increas\w+|"
    r"decreas\w+|differ\w*|gains?|loss|losses|rise|rises|fall|falls|drops?|grow\w*|"
    r"exceed\w*|outperform\w*|returns?|adds?|added|more|less|fewer|than|between|minus|"
    r"versus|vs|(?<!adjusted )spread|gap|margin|lead|ratio|sum|combined|cumulative|"
    r"before|after|prior|later|until|through|since|compared|week of|days|times)\b",
    re.IGNORECASE,
)

# A column can have these words in its name although nothing else says them.
GENERAL = frozenset("amount close last level observation price".split())
# And a source can leave these words of the question out.
OPTIONAL = frozenset(
    "close company ending final following index indice last level market official period "
    "price published released retail share spot stock ticker trading".split()
)
# But these make it another series, unless the question says them too: other ways to
# measure the same thing, and groups of people and places that are only a part of it.
# "Daily Treasury ... Rates" is only the name of the official page of the bond yields.
ANOTHER = re.compile(
    r"\b(core|real(?!.time)|nominal|(?:un)?adjusted|average|mean|median|chang\w+|"
    r"growth|daily(?! treasury)|weekly|monthly|quarterly|annual\w*|yearly|"
    r"[ymq][/o][ymq]|per capita|u-?[1-6]|insured|(?:long|short)[- ]term|preliminary|"
    r"initial|continu(?:ing|ed)|headline|nonfarm|private|ratio|futures|forecasts?|"
    r"projec\w+|estimat\w+|cumulative|previous|revised|net|gross|cash|classic|men|"
    r"women|male|female|black|white|hispanic|asian|youth|teen\w*|urban|rural|"
    r"uk|united kingdom|euro area|eurozone|canada|mexico|japan|china|germany|france|"
    r"italy|spain|india|brazil|australia|(?:south )?korea|switzerland|alabama|alaska|"
    r"arizona|arkansas|california|colorado|connecticut|delaware|florida|georgia|hawaii|"
    r"idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|maine|maryland|"
    r"massachusetts|michigan|minnesota|mississippi|missouri|montana|nebraska|nevada|"
    r"new (?:hampshire|jersey|mexico|york)|(?:north|south) (?:carolina|dakota)|ohio|"
    r"oklahoma|oregon|pennsylvania|rhode island|tennessee|texas|utah|vermont|"
    r"(?:west )?virginia|washington|wisconsin|wyoming)\b",
    re.IGNORECASE,
)

SPANS = {
    "year": "y|yrs?|years?",
    "month": "m|mos?|months?",
    "week": "w|wks?|weeks?",
    "day": "d|days?",
}
LENGTH = rf"\d+(p\d+)?({'|'.join(SPANS)})"  # such as 10year or 1p5month

# If the question and the table say a unit, it must be the same.
UNITS = {
    "percent": r"%|\bper ?cent|\bpct\b",
    "basis points": r"\bbasis points?\b|\bbps?\b",
    "dollars": r"\$|\busd\b|\bdollars?\b",
    "euros": r"€|\beur\b|\beuros?\b(?! area)",
    "pounds": r"£|\bgbp\b|\bsterling\b",
    "yen": r"¥|\bjpy\b|\byen\b",
    "yuan": r"\bcny\b|\brmb\b|\byuan\b",
    "pesos": r"\bmxn\b|\bpesos?\b",
}
# These must be in both or in none of them.
SIZES = {
    "thousand": r"\bthousands?\b|\b000s\b",
    "million": r"\bmillions?\b(?! btu)|\bmn\b",
    "billion": r"\bbillions?\b|\bbn\b",
    "trillion": r"\btrillions?\b|\btn\b",
}


class Period(Enum):
    """What a date names."""

    DAY = "day"
    MONTH = "month"
    QUARTER = "quarter"
    YEAR = "year"


@dataclass(frozen=True)
class Source:
    """A source that the team has approved. The code says what it measures."""

    name: str  # the records of the season use it to name the series
    about: str  # the words that a question can use for it
    unit: str
    kind: Kind
    tables: tuple[Table, ...]
    seasonal: bool = False  # rule 4: it follows the weather, the holidays or the week


@dataclass(frozen=True)
class Found:
    series: Series
    target: date  # of the value that the question asks for, on the series' own calendar


@dataclass(frozen=True)
class _Column:
    source: Source
    about: str  # with the title of its table
    name: str
    signs: str  # the ones in its cells, such as $ and %
    period: Period
    dates: tuple[date, ...]  # from the oldest one
    values: tuple[float, ...]

    def gap(self) -> float:
        return median((b - a).days for a, b in pairwise(self.dates[-VALUES:]))


def find(
    question: NumericQuestion, sources: Iterable[Source], today: date
) -> Found | str:
    """The series that holds the answer, or the reason why there is none.

    It leaves out the values from `today` on, because they are not final yet.
    """
    title = f"{question.question_text} ({question.group_question_option or ''})"
    title = _on_the_last_day(title)
    unit = question.unit_of_measure or ""
    if NOT_ONE_VALUE.search(title):
        return OTHER
    columns = [
        column
        for source in sources
        for table in source.tables
        for column in _columns(source, table, today)
    ]
    if not columns:
        return NO_TABLE
    dates = moments(title)
    targets = {c: target for c in columns if (target := _target(c, dates))}
    if not targets:
        return NO_DATE

    related = [column for column in targets if _is_about(column, question, title)]
    if not related:
        return UNRELATED
    fitting = [column for column in related if _has_the_unit(column, f"{title} {unit}")]
    if not fitting:
        return OTHER_UNIT

    # "What will X close at?" has all the words of "Close", but not those of "Price".
    asked = plain(_without_dates(title))
    names = {column: len(plain(column.name) & asked) for column in fitting}
    best = [column for column in fitting if names[column] == max(names.values())]
    # The same series can be in two sources, and one of them can start earlier.
    if len({(c.dates[-VALUES:], c.values[-VALUES:]) for c in best}) > 1:
        return SEVERAL
    column = max(best, key=lambda column: len(column.dates))
    # "Rate" is not the right one if the rules also talk of "Adjusted rate".
    if any(_measures(other.name) - _measures(column.name) for other in fitting):
        return SEVERAL
    source = column.source
    series = Series(
        dates=column.dates,
        values=column.values,
        unit=source.unit,
        source=f"{source.name} {column.name}".strip(),
        kind=source.kind,
        seasonal=source.seasonal,
    )
    return Found(series, targets[column])


def plain(text: str) -> set[str]:
    """The words of a text. "10-year", "10 Yr" and "10Y" are the same one. So are "Brent
    crude oil" and "Brent", or "UST" and "Treasury"."""
    text = re.sub(r"\b(brent|wti) crude( oil)?\b", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bUST\b", "Treasury", text)
    text = re.sub(r"(?<=\d)\.(?=\d)", "p", text)  # 1.5 is one word, and not two
    for span, ways in SPANS.items():
        way = rf"\b(\d+(?:p\d+)?)[- ]?(?:{ways})\b"
        text = re.sub(way, rf" \1{span} ", text, flags=re.IGNORECASE)
    found = words(text) | set(re.findall(r"(?<![\w.,])\d(?![\w.,])", text))
    return {re.sub(r"^(clos|approv)(e|es|ed|ing|al)$", r"\1e", word) for word in found}


def _is_about(column: _Column, question: NumericQuestion, title: str) -> bool:
    """Whether a column measures what the question asks, by what its source says."""
    said = f"{column.name} {column.about}"
    rules = f"{title} {question.resolution_criteria} {question.fine_print}"
    if _measures(said) - _measures(rules):
        return False
    wanted = plain(_without(SIZES, _without_dates(title)))
    # A name such as "Open" or "Volume" has nothing to do with the rest.
    name = plain(_without(SIZES, _without(UNITS, column.name)))
    known = plain(f"{column.about} {question.unit_of_measure or ''}")
    if name - wanted - known - GENERAL - _measures(rules):
        return False
    # The source has every word of the title that tells a series from others, and more
    # than half of them all.
    absent = wanted - plain(said)
    return absent <= OPTIONAL and 2 * len(absent) < len(wanted)


def _measures(text: str) -> set[str]:
    """The words that tell a series from a similar one, such as "core" or "12-month"."""
    found = {word.lower().replace("-", " ") for word in ANOTHER.findall(text)}
    return found | {word for word in plain(text) if re.fullmatch(LENGTH, word)}


def _without(signs: dict[str, str], text: str) -> str:
    for sign in signs.values():
        text = re.sub(sign, " ", text, flags=re.IGNORECASE)
    return text


def _has_the_unit(column: _Column, asked: str) -> bool:
    said = f"{column.name} {column.about} {column.signs} {column.source.unit}"
    units = _named(UNITS, asked)
    same = not units or _named(UNITS, said) <= units
    return same and _named(SIZES, said) == _named(SIZES, asked)


def _named(signs: dict[str, str], text: str) -> set[str]:
    found = (name for name, sign in signs.items() if re.search(sign, text, re.I))
    return set(found)


# ------------------------------------------------------------------------------ dates

NAMES = "jan feb mar apr may jun jul aug sep oct nov dec".split()
ORDINALS = "first second third fourth".split()
NAME = (
    r"(?P<name>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
WEEKDAY = r"(?:(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?,? )?"
DAY, MONTH = r"(?P<day>\d{1,2})", r"(?P<month>\d{1,2})"
YEAR = r"(?<!russell )(?P<year>(?:18|19|20)\d\d)"  # the Russell 2000 is an index
QUARTER = r"q(?P<quarter>[1-4])"

# How a date can be written, in a table or in a title. The first ones go first, because
# "August 17, 2026" also has a year in it.
ANYWHERE = [
    (Period.DAY, rf"{YEAR}-{MONTH}-{DAY}"),
    (Period.DAY, rf"{WEEKDAY}{NAME} {DAY}(?:st|nd|rd|th)?,? {YEAR}"),
    (Period.DAY, rf"{WEEKDAY}{DAY}(?:st|nd|rd|th)?[- ]{NAME},?[- ]{YEAR}"),
    (Period.MONTH, rf"{NAME},?[- ]{YEAR}"),
    (Period.QUARTER, rf"{QUARTER}[- ]?{YEAR}"),
    (Period.QUARTER, rf"{YEAR}[- ]?{QUARTER}"),
    (Period.YEAR, YEAR),
]
IN_TABLES = [
    *ANYWHERE,
    (Period.DAY, rf"{YEAR}-{MONTH}-{DAY}[T ]\d.*"),
    (Period.DAY, rf"{YEAR}[/.]{MONTH}[/.]{DAY}"),
    (Period.DAY, rf"{MONTH}[/.-]{DAY}[/.-]{YEAR}"),
    (Period.DAY, rf"{DAY}[/.-]{MONTH}[/.-]{YEAR}"),
    (Period.MONTH, rf"{YEAR}[- ]{NAME}"),
    (Period.MONTH, rf"{YEAR}[-/m]{MONTH}"),
]
IN_TITLES = [
    (Period.QUARTER, rf"(?P<ordinal>{'|'.join(ORDINALS)}) quarter (?:of )?{YEAR}"),
    (Period.MONTH, rf"{NAME}-(?P<short>\d\d)"),  # "Sep-25" in the name of a subquestion
    *ANYWHERE,
]
# "Published on February 5, 2027" does not say of which day the value is.
PUBLISHED = [
    re.compile(
        r"\b(?:published|released|reported|announced)(?: by (?:(?! be )[\w .'-])+)? on "
        + p,
        re.IGNORECASE,
    )
    for _, p in ANYWHERE
]
IN_TABLES = [(period, re.compile(p, re.IGNORECASE)) for period, p in IN_TABLES]
IN_TITLES = [
    (period, re.compile(rf"(?<![\w/-]){p}(?![\w/-])", re.IGNORECASE))
    for period, p in IN_TITLES
]
MOSTLY = 0.8  # of the cells of a column of dates. The others can be a total or a note

# "The ending value of X for these biweekly periods of Q4 2026? (Dec 7 - Dec 18)" asks for
# the value of one day. The title of a question in a group can say its period twice.
PERIOD = re.compile(
    rf"(?P<asked>\bending value\b.*) for these (?:\w+ )?periods of {QUARTER} {YEAR}\?? "
    rf"(?P<period>\({NAME.replace('?P<name>', '?:')} \d{{1,2}} ?[-–] ?{NAME} {DAY}\))"
    r"(?: (?P=period))*",
    re.IGNORECASE,
)


def moments(title: str) -> dict[Period, set[date]]:
    """The days, months, quarters and years in a title, by the first day of each one.

    It is empty if the title names a month without its year.
    """
    for pattern in PUBLISHED:
        title = pattern.sub(" ", title)
    found = defaultdict(set)
    for period, pattern in IN_TITLES:
        for match in pattern.finditer(title):
            if day := _date(match):
                found[period].add(day)
        title = pattern.sub(" ", title)
    # Only with a capital letter, because "may" is also a verb.
    return {} if re.search(rf"\b(?=[A-Z])(?i:{NAME})\b", title) else found


def _on_the_last_day(title: str) -> str:
    """The title of a question about a period, with the date of its last day."""

    def write(match: re.Match) -> str:
        last = _date(match)  # in the year of the quarter
        if last is None:
            return match[0]
        if last < date(last.year, 3 * int(match["quarter"]) - 2, 1):
            last = last.replace(year=last.year + 1)  # such as (Dec 21 - Jan 1)
        return f"{match['asked']} on {last}"

    return PERIOD.sub(write, title)


def _without_dates(title: str) -> str:
    for _, pattern in IN_TITLES:
        title = pattern.sub(" ", title)
    return title


def _date(match: re.Match) -> date | None:
    """The first day of what a match names."""
    parts = defaultdict(lambda: None, match.groupdict())
    year = int(parts["year"] or 2000 + int(parts["short"]))
    if parts["name"]:
        month = NAMES.index(parts["name"][:3].lower()) + 1
    elif parts["ordinal"]:
        month = 3 * ORDINALS.index(parts["ordinal"].lower()) + 1
    elif parts["quarter"]:
        month = 3 * int(parts["quarter"]) - 2
    else:
        month = int(parts["month"] or 1)
    try:
        return date(year, month, int(parts["day"] or 1))
    except ValueError:
        return None


def _target(column: _Column, asked: dict[Period, set[date]]) -> date | None:
    """The date of the answer, on the calendar of a column."""
    named = {period for period, dates in asked.items() if dates}
    recent = column.dates[-VALUES:]
    period, gap = column.period, column.gap()
    month_ends = False
    if period is Period.DAY and 28 <= gap <= 31:
        # One value per month. On the first or the last day, it is the value of that
        # month. On another day, it can be when an older one was published.
        month_ends = all(day == _end(Period.MONTH, day) for day in recent)
        if not month_ends and any(day.day > 1 for day in recent):
            return None
        period = Period.MONTH
    if period is Period.DAY and not (gap <= 1 or 5 <= gap <= 9):
        return None
    # A title can also say on which day the value of a month will be published.
    if len(asked.get(period, ())) != 1 or not named <= {period, Period.DAY}:
        return None
    (target,) = asked[period]
    # A weekly series only has values on one day of the week, a market has none on
    # weekends, and a series by month can have one value every three.
    if period is Period.DAY:
        days = column.dates if gap <= 1 else recent[-1:]
        fits = target.weekday() in {day.weekday() for day in days}
    else:
        *known, asked_for = (12 * day.year + day.month for day in (*recent, target))
        between = median(b - a for a, b in pairwise(known))
        fits = between and (asked_for - known[-1]) % between == 0
    if not fits:
        return None
    return _end(period, target) if month_ends else target


def _end(period: Period, day: date) -> date:
    """The last day of the day, month, quarter or year that holds a day."""
    month = {
        Period.DAY: None,
        Period.MONTH: day.month,
        Period.QUARTER: (day.month + 2) // 3 * 3,
        Period.YEAR: 12,
    }[period]
    return date(day.year, month, monthrange(day.year, month)[1]) if month else day


# ------------------------------------------------------------------------------ cells

NUMBER = re.compile(
    r"([-+−]?)\s*[$€£¥]?\s*((?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:e[-+]?\d+)?)\s*%?",
    re.IGNORECASE,
)
SIGN = re.compile(r"[$€£¥%]")
NOTHING = frozenset(["", "-", "–", "—", ".", "n/a", "na", "nan", "null", "none"])


def _columns(source: Source, table: Table, today: date) -> Iterator[_Column]:
    """The columns of numbers of a table that has only one column of dates."""
    if not (dated := dates_of(table)):
        return
    where, period, dates = dated
    columns = zip(*table.rows[table.header :])
    for place, (name, column) in enumerate(zip(table.names(), columns)):
        numbers = None if place == where else _numbers(column)
        if numbers is None:
            continue
        known = [
            (day, number)
            for day, number in zip(dates, numbers)
            if day and number is not None and _end(period, day) < today
        ]
        if len(known) >= VALUES:
            days, values = zip(*sorted(known))
            about = f"{source.about} {table.title}"
            signs = " ".join(sorted(set(SIGN.findall(" ".join(column)))))
            yield _Column(source, about, name, signs, period, days, values)


def dates_of(table: Table) -> tuple[int, Period, list[date | None]] | None:
    """The only column of dates in a table: its place, what each date names, and the
    dates of the rows."""
    columns = enumerate(zip(*table.rows[table.header :]))
    found = [(place, *read) for place, cells in columns if (read := _dates(cells))]
    return found[0] if len(found) == 1 else None


def _dates(cells: Sequence[str]) -> tuple[Period, list[date | None]] | None:
    """The dates of a column, if all of them are written in one way and only one way
    can be right. 01/02/2026 can be in January or in February."""
    ways = []
    first = [cell for cell in cells if cell][:VALUES]
    for period, pattern in IN_TABLES:
        if not any(map(pattern.fullmatch, first)):
            continue
        matches = (pattern.fullmatch(cell) for cell in cells)
        dates = [_date(match) if match else None for match in matches]
        count = len(dates) - dates.count(None)
        if count >= max(VALUES, MOSTLY * sum(map(bool, cells))):
            ways.append((period, dates))
    return ways[0] if len(ways) == 1 else None


def _numbers(cells: Sequence[str]) -> list[float | None] | None:
    """The numbers of a column, and None where it has nothing. If a cell says anything
    else, such as "5.2 million", nobody can tell what the others mean."""
    numbers: list[float | None] = []
    for cell in cells:
        match = NUMBER.fullmatch(cell)
        if cell.lower() in NOTHING:
            numbers.append(None)
        elif match and match[2]:
            number = float(match[2].replace(",", ""))
            numbers.append(-number if match[1] in ("-", "−") else number)
        else:
            return None
    return numbers
