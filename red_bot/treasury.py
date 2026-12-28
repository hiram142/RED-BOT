"""The official yields of the U.S. Treasury, the first source that the team approved.

Many questions about them cite FRED, which the bot never opens. FRED repeats the numbers
that the Treasury publishes every afternoon, in a file for anyone to use. So the bot
reads that file, for two things:

- The models get the last values of the yields that the question names.
- The motor gets a series only if the rules of the question say that one of these
  numbers decides it, and every page that they cite has the same numbers. Other sites
  measure the same yields at another time or in another way.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime

from forecasting_tools.data_models.questions import MetaculusQuestion, NumericQuestion

from red_bot.motor import Kind
from red_bot.pages import Table, read
from red_bot.series import Found, Source, find, plain
from red_bot.web import Unread, Web

# One for each year. The page of the Treasury with these rates offers it as a CSV.
FILE = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
# The yields that FRED repeats, by their names in the file.
CODES = {
    "1 Mo": "DGS1MO",
    "3 Mo": "DGS3MO",
    "6 Mo": "DGS6MO",
    "1 Yr": "DGS1",
    "2 Yr": "DGS2",
    "3 Yr": "DGS3",
    "5 Yr": "DGS5",
    "7 Yr": "DGS7",
    "10 Yr": "DGS10",
    "20 Yr": "DGS20",
    "30 Yr": "DGS30",
}
OLDEST = 7  # days. If the last value has more, the file is not up to date

TITLE = "Daily Treasury Par Yield Curve Rates"
NOTE = (
    "These are the official yields of the U.S. Treasury, in percent, from quotes of "
    "about 3:30 PM in New York. FRED repeats them in its series DGS1MO to DGS30. Other "
    "sites can differ by a few hundredths."
)
# What the title of a question can say of them. With another word that says something,
# such as "auction" or "inflation", it asks for another thing.
ABOUT = (
    f"{TITLE}. Market Yield on U.S. Treasury Securities at Constant Maturity, Quoted on "
    "an Investment Basis. Benchmark notes and bonds of the government, Department of the "
    f"Treasury. FRED, Federal Reserve. {' '.join(CODES.values())}"
)

CODE = re.compile(r"\bDGS\d+(?:MO)?\b", re.IGNORECASE)
TREASURY = re.compile(r"\b(?:treasury|treasuries|UST)\b", re.IGNORECASE)
YIELD = re.compile(r"\b(?:yields?|rates?|bonds?|notes?|maturity)\b", re.IGNORECASE)
# The Treasury publishes these apart.
NOT_THESE = re.compile(r"\b(?:real|inflation|tips|bills?|discount)\b", re.IGNORECASE)

# How the rules of a question can say that these numbers decide it.
NAMED = re.compile(rf"{CODE.pattern}|\bpar yield|daily_treasury_yield_curve", re.I)
# What they say if it is something else: a number that comes from several days, or the
# one of a site that measures the yields in another way.
SOMETHING_ELSE = re.compile(
    r"\b(?:averag\w+|highest|lowest|maximum|minimum|CNBC|Bloomberg|Reuters|Yahoo|"
    r"MarketWatch|TradingView|Trading Economics|investing\.com|Wall Street Journal|WSJ|"
    r"TNX|TYX|FVX|IRX)\b",
    re.IGNORECASE,
)
# The addresses that have the same numbers. In FRED and in the Treasury there are others,
# such as the average of each month, the real yields or the rates of the bills.
SAME = re.compile(
    r"https?://(?:"
    r"\w+\.stlouisfed\.org/.*(?:series/|data/|id=)DGS\d+(?:MO)?(?![\w,%])"
    r"(?!.*(?:fq|frequency|units|transformation)=)|"
    r"(?:home\.|www\.)?treasury\.gov/.*interest-rate(?!.*(?:real|bill|long))|"
    r"(?:www\.)?federalreserve\.gov/releases/h15"
    r")",
    re.IGNORECASE,
)

NOT_APPROVED = "no approved source has it"
OLD = "its last value is too old"


@dataclass(frozen=True)
class Yields:
    names: tuple[str, ...]
    files: tuple[str, ...]  # the addresses that the bot read
    table: Table  # a row for each day, from the newest one


def named(question: MetaculusQuestion) -> tuple[str, ...]:
    """The yields that a question names, by their names in the file."""
    title = _title(question)
    codes = {code.upper() for code in CODE.findall(f"{title} {_rules(question)}")}
    about = TREASURY.search(title) and YIELD.search(title)
    lengths = plain(title) if about and not NOT_THESE.search(title) else set()
    return tuple(
        name for name, code in CODES.items() if code in codes or plain(name) <= lengths
    )


def look(names: tuple[str, ...], web: Web, today: date) -> Yields:
    """The yields with those names, until today. Raises Unread if the bot cannot have
    the last ones.

    It reads the files of this year and of the one before, because the first one is too
    short in January.
    """
    values: dict[date, tuple[str, ...]] = {}
    files, reasons = [], []
    for year in (today.year, today.year - 1):
        file = FILE.format(year=year)
        try:
            page = web.read(file)
        except Unread as reason:
            reasons.append(reason)
            continue
        files.append(file)
        for table in read(page).tables():  # none, before the first value of a year
            values |= _values(table, names)
    days = sorted((day for day in values if day <= today), reverse=True)
    if not days or (today - days[0]).days > OLDEST:
        raise reasons[0] if reasons else Unread(OLD)
    rows = [("Date", *names), *((str(day), *values[day]) for day in days)]
    return Yields(names, tuple(files), Table(tuple(rows), header=1))


def _values(table: Table, names: tuple[str, ...]) -> dict[date, tuple[str, ...]]:
    """The numbers of each day. Any change in the file is an error, and not a guess."""
    columns = table.names()
    first, *places = (columns.index(name) for name in ("Date", *names))
    return {
        datetime.strptime(row[first], "%m/%d/%Y").date(): tuple(row[p] for p in places)
        for row in table.rows[table.header :]
    }


def find_series(
    question: NumericQuestion, cited: list[str], yields: Yields | None, today: date
) -> Found | str:
    """The series for the motor, or the reason why there is none.

    `cited` has all the addresses in the rules of the question, and `yields` the ones
    that it names, if there are any and the bot could read them.
    """
    rules = f"{_title(question)} {_rules(question)} {' '.join(cited)}"
    if (
        yields is None
        or len(yields.names) > 1
        or not NAMED.search(rules)
        or SOMETHING_ELSE.search(rules)
        or not all(map(SAME.match, cited))
    ):
        return NOT_APPROVED
    source = Source(TITLE, ABOUT, "percent", Kind.RATE, (yields.table,))
    return find(question, [source], today)


def _title(question: MetaculusQuestion) -> str:
    return f"{question.question_text} {question.group_question_option or ''}"


def _rules(question: MetaculusQuestion) -> str:
    return f"{question.resolution_criteria or ''} {question.fine_print or ''}"
