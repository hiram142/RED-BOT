"""The official yields of the Treasury: which questions name them, and which ones they
decide. A series that is not the right one is the worst mistake."""

from datetime import date, timedelta

import pytest
from fake_treasury import NAMES, number
from fake_web import gives
from test_series import question

from red_bot import series, treasury, web
from red_bot.motor import Kind
from red_bot.pages import Table
from red_bot.research import links
from red_bot.series import Found
from red_bot.treasury import CODES, NOT_APPROVED, OLD, find_series, look, named
from red_bot.web import Unread, Web

TODAY = date(2027, 1, 27)
FRED = "https://fred.stlouisfed.org/series"
RATES = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView"
H15 = "https://www.federalreserve.gov/releases/h15/"
TITLE = "What will the 10-year Treasury yield be on February 5, 2027?"
RULES = f"The value of the series DGS10 of [FRED]({FRED}/DGS10) for that day."


def asked(title: str = TITLE, rules: str = RULES, fine: str = "", unit: str = "%"):
    found = question(title, unit=unit)
    found.resolution_criteria, found.fine_print = rules, fine
    return found


def test_the_names_in_the_file():
    assert set(CODES) < set(NAMES)
    assert len(set(CODES.values())) == len(CODES) == 11


# ----------------------------------------------------- the yields that a question names


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (TITLE, "10 Yr"),
        ("What will the US 10-year Treasury par yield be on Monday?", "10 Yr"),
        ("What will be the ending value of the UST 10Y Yield?", "10 Yr"),
        (
            'the value of "Yield on U.S. Treasury Securities at 1-Month Maturity"',
            "1 Mo",
        ),
        ("U.S. Treasury Securities at 10-Year Constant Maturity", "10 Yr"),
        ("Will the 30-year treasury bond stay over 5% for 10 days?", "30 Yr"),
        ("Will the 2-year Treasury yield be over the 10-year one?", "2 Yr,10 Yr"),
        ("What will DGS5 be?", "5 Yr"),
        ("The high yield of the Treasury's 30-year bond auction", "30 Yr"),
        ("What will be the Japanese 10Y Bond Yield on December 30, 2026?", ""),
        ("What will be the average US 30-year Fixed-Rate Mortgage?", ""),
        ("Will the Treasury Secretary leave within 2 years?", ""),
        ("What will the 5-month Treasury yield be?", ""),
        ("What will the Treasury yield be on January 10, 2027?", ""),
        ("The discount rate of the 3-month Treasury bill", ""),
        ("Yield on U.S. Treasury Securities at 5-Year, Inflation-Indexed", ""),
        ("What will the 10-year Treasury real yield be?", ""),
        ("Will the 5-year TIPS of the Treasury yield over 2%?", ""),
    ],
)
def test_the_yields_in_a_title(title, expected):
    assert ",".join(named(asked(title, "Any rules"))) == expected


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        (f"See {FRED}/DGS30.", "30 Yr"),
        (f"[DGS30]({FRED}/DGS30) less [DGS10]({FRED}/DGS10)", "10 Yr,30 Yr"),
        ("The series dgs1mo of FRED", "1 Mo"),
        ("`https://api.stlouisfed.org/x?series_id=DGS2`.", "2 Yr"),
        ("The series DGS4 or DGS10X", ""),
        ("The series GS10, WGS10YR, DFII10 or T10Y2Y", ""),
        ("The 10-year Treasury yield", ""),
        ("", ""),
    ],
)
def test_the_yields_in_the_rules(rules, expected):
    """There they need the code of FRED, because rules talk about many other things."""
    assert ",".join(named(asked("What will it be?", rules))) == expected
    assert ",".join(named(asked("What will it be?", "", fine=rules))) == expected


def test_the_name_of_a_subquestion_counts():
    of_a_group = asked("What will these Treasury yields be?", "Any rules")
    of_a_group.group_question_option = "5-year"
    assert named(of_a_group) == ("5 Yr",)


def test_a_question_without_rules():
    empty = asked()
    empty.resolution_criteria = empty.fine_print = None
    assert named(empty) == ("10 Yr",)


# --------------------------------------------------------------------------- the file


def test_the_last_values_of_two_years(official):
    official.publish(date(2027, 1, 26))
    found = look(("2 Yr", "10 Yr"), Web(), TODAY)
    names, *rows = found.table.rows
    assert (names, found.table.header) == (("Date", "2 Yr", "10 Yr"), 1)
    days = [date.fromisoformat(row[0]) for row in rows]
    assert days == sorted(set(days), reverse=True)
    assert (days[0], days[-1]) == (date(2027, 1, 26), date(2026, 1, 1))
    assert len(days) == 279
    for day, *values in rows:
        day = date.fromisoformat(day)
        assert values == [number("2 Yr", day), number("10 Yr", day)]
    assert found.files == tuple(treasury.FILE.format(year=y) for y in (2027, 2026))


def test_the_values_after_a_day_do_not_count(official):
    """To try the bot with a closed question, as if it answered it then."""
    official.publish(date(2027, 1, 26))
    rows = look(("10 Yr",), Web(), date(2027, 1, 15)).table.rows
    assert rows[1] == ("2027-01-15", number("10 Yr", date(2027, 1, 15)))


@pytest.mark.parametrize("kind", ["text/csv", "text/html"])
def test_the_first_days_of_a_year(official, kind):
    """The file is empty, or it does not exist, until the first value of the year."""
    official.publish(date(2026, 12, 31))
    official.give(2027, official.header(), kind)
    found = look(("10 Yr",), Web(), date(2027, 1, 4))
    assert found.table.rows[1][0] == "2026-12-31"
    del official.web.pages[treasury.FILE.format(year=2027)]
    found = look(("10 Yr",), Web(), date(2027, 1, 4))
    assert found.files == (treasury.FILE.format(year=2026),)


@pytest.mark.parametrize(("today", "expected"), [(11, True), (12, False)])
def test_a_file_that_is_not_up_to_date(official, today, expected):
    official.publish(date(2027, 1, 4))
    when = date(2027, 1, today)
    if expected:
        assert look(("10 Yr",), Web(), when).table.rows[1][0] == "2027-01-04"
        return
    with pytest.raises(Unread, match=OLD):
        look(("10 Yr",), Web(), when)


def test_without_the_file_of_this_year(official):
    """The last value of the year before is not the last one."""
    official.publish(date(2027, 1, 26))
    del official.web.pages[treasury.FILE.format(year=2027)]
    with pytest.raises(Unread, match="error 404"):
        look(("10 Yr",), Web(), TODAY)


def test_without_the_file_of_the_year_before(official):
    official.publish(date(2027, 1, 26))
    official.web.pages[treasury.FILE.format(year=2026)] = gives(status=500)
    found = look(("10 Yr",), Web(), TODAY)
    assert found.table.rows[-1][0] == "2027-01-01"
    assert len(found.files) == 1


@pytest.mark.parametrize(
    ("old", "new"),
    [('"10 Yr"', '"10-Yr"'), ("Date", "Day"), ("01/26/2027", "26 Jan 2027")],
)
def test_any_change_in_the_file_is_an_error(official, old, new):
    official.publish(date(2027, 1, 26))
    file = treasury.FILE.format(year=2027)
    text = Web().read(file).text
    assert text.count(old) == 1
    official.give(2027, text.replace(old, new))
    with pytest.raises(ValueError):
        look(("10 Yr",), Web(), TODAY)


def test_the_real_address():
    """The one that the site offers. The simulated web has it without its "s"."""
    file = treasury.FILE.format(year=2027)
    assert file.startswith("https://home.treasury.gov/resource-center/")
    assert file.count("2027") == 2 and "type=daily_treasury_yield_curve&" in file


# ----------------------------------------------------------------- the series for the motor


@pytest.fixture
def search(official):
    official.publish(date(2027, 1, 26))

    def find(given, today: date = TODAY):
        names = named(given)
        yields = look(names, Web(), today) if names else None
        return find_series(given, links(given), yields, today)

    return find


def test_a_series(search):
    found = search(asked(unit="pp"))
    assert found.target == date(2027, 2, 5)
    dates = found.series.dates
    assert (dates[0], dates[-1]) == (date(2026, 1, 1), date(2027, 1, 26))
    assert found.series.values == tuple(float(number("10 Yr", day)) for day in dates)
    # One name for all the questions about it, whatever unit they say.
    assert found.series.source == "Daily Treasury Par Yield Curve Rates 10 Yr"
    assert (found.series.unit, found.series.kind) == ("percent", Kind.RATE)
    assert not found.series.seasonal


@pytest.mark.parametrize("name", CODES)
def test_each_yield(search, name):
    span = name.replace("Mo", "month").replace("Yr", "year").replace(" ", "-")
    title = TITLE.replace("10-year", span)
    found = search(asked(title, RULES.replace("DGS10", CODES[name])))
    assert found.series.source.endswith(f"Rates {name}")
    assert found.series.values[-1] == float(number(name, date(2027, 1, 26)))
    # With the code of another one, the title and the rules do not agree.
    other = "DGS5" if name != "5 Yr" else "DGS7"
    assert search(asked(title, RULES.replace("DGS10", other))) == NOT_APPROVED


@pytest.mark.parametrize(
    "title",
    [
        "What will the US 10-year Treasury par yield be at the close on Friday, "
        "February 5, 2027?",
        "What will the U.S. 10-year Treasury constant maturity yield (DGS10) be on "
        "February 5, 2027?",
        'What will be the value of "Market Yield on U.S. Treasury Securities at 10-Year '
        'Constant Maturity, Quoted on an Investment Basis" on 2027-02-05?',
        "What will be the ending value of the UST 10Y Yield for these biweekly periods of "
        "Q1 2027? (Jan 25 - Feb 5)",
        "What will the yield of the 10-year note of the U.S. Department of the Treasury "
        "close at on February 5, 2027, according to FRED?",
        "What will the benchmark 10-year US government bond yield be on February 5, 2027?",
    ],
)
def test_the_ways_to_ask_for_a_yield(search, title):
    assert search(asked(title)).target == date(2027, 2, 5)


@pytest.mark.parametrize(
    "words",
    [
        "10-year Treasury real yield",
        "10-year Treasury yield, inflation-indexed",
        "average 10-year Treasury yield",
        "highest 10-year Treasury yield",
        "change in the 10-year Treasury yield",
        "10-year Treasury yield spread",
        "10-year Treasury yield minus the federal funds rate",
        "high yield of the 10-year Treasury auction",
        "10-year Treasury futures price",
        "10-year Treasury bill discount rate",
        "on-the-run 10-year Treasury yield",
        "10-year Japanese government bond yield",
        "Moody's Aaa bond yield relative to the 10-year Treasury yield",
        "ICE BofA 10-year Treasury index yield",
        "10-year fixed mortgage rate",
        "10-year Treasury yield one day after the meeting",
        "2-year Treasury yield",
        "Treasury yield (^TNX)",
        "price of ACME",
    ],
)
def test_titles_that_ask_for_something_else(search, words):
    """Although the rules say that DGS10 decides them, which would be a contradiction."""
    found = search(asked(f"What will be the {words} on February 5, 2027?"))
    assert isinstance(found, str)


@pytest.mark.parametrize(
    "title",
    [
        TITLE.replace("on February 5, 2027", "in February 2027"),
        TITLE.replace(", 2027", ""),
        TITLE.replace("February 5", "February 6"),  # a Saturday
        TITLE.replace("on February", "on February 4, 2027 and February"),
        TITLE.replace("be on", "published by FRED on"),
    ],
)
def test_titles_without_one_day_with_a_value(search, title):
    assert search(asked(title)) == series.NO_DATE


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        (RULES, True),
        ("The value of DGS10", True),
        (f"The number at {FRED}/dgs10?x=1#0", True),
        (
            "See `https://api.stlouisfed.org/fred/series/observations?series_id=DGS10`.",
            True,
        ),
        (f"{RULES} If not, the one of the H.15 release ({H15}).", True),
        (f"The Daily Treasury Par Yield Curve Rate, at {RATES}", True),
        (f"[The Treasury]({RATES}?type=daily_treasury_yield_curve&x=202702)", True),
        (f"[It]({RATES}?type=daily\\_treasury\\_yield\\_curve)", True),  # as Markdown
        ("The daily par yield of the Treasury", True),
        (
            f"{RULES} It is like [this one](https://www.metaculus.com/questions/1).",
            True,
        ),
        # Nothing says that the number is one of these.
        ("", False),
        ("The 10-year Treasury yield", False),
        ("The value of the series GS10 of FRED", False),
        ("The yield of a note that sells at its par value", False),
        (f"[FRED]({FRED}/GS10)", False),
        (f"[The Treasury]({RATES})", False),
        (H15, False),
        # Another page can have another number.
        (f"{RULES} See also https://www.cnbc.com/quotes/US10Y", False),
        (f"{RULES} See also https://example.com/DGS10", False),
        (
            f"{RULES} See also https://fred.stlouisfed.org.example.com/series/DGS10",
            False,
        ),
        (f"{RULES} See also https://web.archive.org/web/2026/{FRED}/DGS10", False),
        (f"{RULES} See also {FRED}/GS10", False),
        (f"{RULES} See also {FRED}/DFII10", False),
        (f"{RULES} See also https://fred.stlouisfed.org/graph/?id=DGS10,T10Y2Y", False),
        (f"{RULES} See also https://fred.stlouisfed.org/graph/?id=T10Y2Y,DGS10", False),
        (f"{RULES} See https://fred.stlouisfed.org/graph/?id=DGS10&fq=Monthly", False),
        (f"{RULES} See also https://api.stlouisfed.org/x?id=DGS10&units=chg", False),
        (f"{RULES} See also {RATES}?type=daily_treasury_real_yield_curve", False),
        (f"{RULES} See also {RATES}?type=daily_treasury_bill_rates", False),
        (f"{RULES} See also {RATES}?type=daily_treasury_long_term_rate", False),
        (f"{RULES} See also https://home.treasury.gov/news", False),
        # Two yields.
        (f"{RULES} Less the one of {FRED}/DGS2", False),
        # A number of several days, or of another site.
        (f"{RULES} It will be the average of the week.", False),
        (f"{RULES} It will be the lowest one of the day.", False),
        ("The value at CNBC. If it is not there, DGS10.", False),
        ("The close of ^TNX, which is like DGS10.", False),
    ],
)
def test_the_rules_say_what_decides_the_question(search, rules, expected):
    title = TITLE.replace("yield", "par yield") if "par yield" in rules else TITLE
    for given in (asked(title, rules), asked(title, "", fine=rules)):
        found = search(given)
        assert isinstance(found, Found) is expected
        assert expected or found == NOT_APPROVED


def test_the_title_can_name_the_number(search):
    title = TITLE.replace("yield", "yield (DGS10)")
    assert isinstance(search(asked(title, "The value of that day.")), Found)
    assert search(asked(title, "The value at CNBC.")) == NOT_APPROVED


def test_another_unit(search):
    assert search(asked(unit="basis points")) == series.OTHER_UNIT
    in_the_title = TITLE.replace("yield be", "yield be, in basis points,")
    assert isinstance(search(asked(in_the_title, unit=None)), str)
    for unit in ("%", "percent", "Percent", "pp", "value", "percentage points", None):
        assert isinstance(search(asked(unit=unit)), Found)


def test_the_value_of_today_is_only_for_the_models(official):
    """The site publishes it in the afternoon, but the motor only uses days that ended."""
    official.publish(TODAY)
    yields = look(("10 Yr",), Web(), TODAY)
    assert yields.table.rows[1][0] == str(TODAY)
    found = find_series(asked(), [], yields, TODAY)
    assert found.series.dates[-1] == TODAY - timedelta(1)


def test_what_the_code_says_of_the_source_is_neutral():
    """No word of it makes the source another series, and none is a length of time."""
    assert series._measures(treasury.ABOUT) == set()
    assert not series._named(series.SIZES, treasury.ABOUT)
    assert series._named(series.UNITS, f"{treasury.ABOUT} percent") == {"percent"}


def test_without_the_yields():
    assert find_series(asked(), [], None, TODAY) == NOT_APPROVED


def test_days_without_a_value(official, search):
    """A holiday can be blank or absent, and both leave the same series."""
    text = Web().read(treasury.FILE.format(year=2027)).text
    day = date(2027, 1, 18)
    (line,) = [line for line in text.splitlines() if line.startswith("01/18/2027")]
    blank = f"{day:%m/%d/%Y}" + "," * len(NAMES)
    for new in (blank, blank.replace(",", ",N/A"), ""):
        official.give(2027, text.replace(line, new))
        found = search(asked())
        assert day not in found.series.dates
        assert found.series.dates[-1] == date(2027, 1, 26)


def test_the_table_is_like_any_other(official):
    """The finder and the text for the models can read it."""
    official.publish(date(2027, 1, 26))
    table = look(("10 Yr",), Web(), TODAY).table
    assert isinstance(table, Table)
    place, period, dates = series.dates_of(table)
    assert (place, period) == (0, series.Period.DAY)
    assert dates[0] == TODAY - timedelta(1)


def test_the_pages_of_the_other_sources_stay_closed(official):
    official.publish(date(2027, 1, 26))
    with pytest.raises(Unread, match=web.CLOSED):
        Web().read(f"{FRED}/DGS10")
