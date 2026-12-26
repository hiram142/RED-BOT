"""The search for the series of a question. If anything is in doubt, there is none."""

import random
from datetime import date, timedelta

import pytest
from fake_site import post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot import series
from red_bot.motor import SAME_DATE, Kind, evaluate
from red_bot.pages import Table
from red_bot.series import Found, Period, Source, find, moments

TODAY = date(2026, 12, 25)
CLOSE = "What will ACME close at on January 4, 2027?"


def question(title: str, kind="numeric", unit="$", option=None, **extra):
    raw = post(1, kind, **extra)
    raw["title"] = raw["question"]["title"] = title
    raw["question"]["unit"] = unit
    asked = DataOrganizer.get_question_from_post_json(raw)
    asked.group_question_option = option
    return asked


def days(count: int, last: date = date(2026, 12, 24), step: int = 1) -> list[date]:
    """Dates from the newest to the oldest one, as most pages write them."""
    return [last - timedelta(step * n) for n in range(count)]


def months(count: int, year: int = 2026, month: int = 11) -> list[date]:
    places = [12 * year + month - 1 - n for n in range(count)]
    return [date(place // 12, place % 12 + 1, 1) for place in places]


def noise(count: int, start: float = 50.0) -> list[float]:
    """Values without any season."""
    chance = random.Random(7)
    values = [start]
    while len(values) < count:
        values.append(round(values[-1] + chance.gauss(0, 1), 2))
    return values


def table(names: str, *columns, title: str = "") -> Table:
    lines = zip(*(map(str, column) for column in columns), strict=True)
    return Table((tuple(names.split("|")), *lines), title, 1)


def search(asked, *tables: Table, title: str = "ACME prices", today: date = TODAY):
    return find(asked, [Source("http://a.com/acme", title, tables)], today)


def good(names: str = "Date|Close", count: int = 20, **options) -> Table:
    return table(names, days(count), noise(count), **options)


# ----------------------------------------------------------------- the series it finds


def test_a_daily_series():
    found = search(question(CLOSE), good())
    assert found.target == date(2027, 1, 4)
    assert found.series.dates == tuple(reversed(days(20)))
    assert found.series.values == tuple(reversed(noise(20)))
    assert found.series.unit == "$"
    assert found.series.source == "http://a.com/acme Close"
    assert found.series.kind == Kind.PRICE
    assert not found.series.seasonal


@pytest.mark.parametrize(
    ("write", "expected"),
    [
        ("%Y-%m-%d", True),
        ("%Y-%m-%dT00:00:00", True),
        ("%Y/%m/%d", True),
        ("%Y.%m.%d", True),
        ("%b %d, %Y", True),
        ("%B %d %Y", True),
        ("%A, %B %d, %Y", True),
        ("%a, %d %b %Y", True),
        ("%d-%b-%Y", True),
        ("%m/%d/%Y", True),
        ("%d/%m/%Y", True),
        ("%d.%m.%Y", True),
        ("%d/%m/%y", False),
        ("%b %d", False),
        ("%H:%M", False),
    ],
)
def test_the_ways_to_write_a_date(write, expected):
    dates = [day.strftime(write) for day in days(20)]
    found = search(question(CLOSE), table("Date|Close", dates, noise(20)))
    if expected:
        assert found.series.dates == tuple(reversed(days(20)))
    else:
        assert found == series.NO_TABLE


def test_days_and_months_that_can_be_changed_for_each_other():
    """01/02/2026 can be in January or in February."""
    dates = [day.strftime("%m/%d/%Y") for day in months(20)]
    asked = question("What will ACME close at in January 2027?")
    assert search(asked, table("Date|Close", dates, noise(20))) == series.NO_TABLE


@pytest.mark.parametrize(
    "write", ["%B %Y", "%b %Y", "%b-%Y", "%Y %b", "%Y-%m", "%YM%m"]
)
def test_a_monthly_series(write):
    dates = [day.strftime(write) for day in months(20)]
    asked = question(
        "What will the ACME rate be for January 2027, reported on February 5, 2027?"
    )
    found = search(asked, table("Month|Rate", dates, noise(20)))
    assert found.target == date(2027, 1, 1)
    assert found.series.dates == tuple(reversed(months(20)))


def test_a_month_by_its_first_or_its_last_day():
    asked = question("What will the ACME rate be in February 2027?")
    firsts = months(20)
    lasts = [day - timedelta(1) for day in firsts]
    others = [day + timedelta(11) for day in firsts]
    assert search(asked, table("Date|Rate", firsts, noise(20))).target == date(
        2027, 2, 1
    )
    assert search(asked, table("Date|Rate", lasts, noise(20))).target == date(
        2027, 2, 28
    )
    # In the middle of the month, it can be the day when an older value was published.
    assert search(asked, table("Date|Rate", others, noise(20))) == series.NO_DATE


@pytest.mark.parametrize("write", ["Q{q} {y}", "{y} Q{q}", "{y}Q{q}", "{y}-Q{q}"])
@pytest.mark.parametrize("when", ["Q1 2027", "the first quarter of 2027"])
def test_a_quarterly_series(write, when):
    quarters = [divmod(4 * 2026 + 2 - n, 4) for n in range(20)]
    dates = [write.format(y=year, q=quarter + 1) for year, quarter in quarters]
    asked = question(f"What will the ACME rate be in {when}?")
    found = search(asked, table("Quarter|Rate", dates, noise(20)))
    assert found.target == date(2027, 1, 1)
    assert found.series.dates[-1] == date(2026, 7, 1)


def test_a_yearly_series():
    dates = range(2025, 2005, -1)
    asked = question("What will the ACME rate be in 2026?")
    found = search(asked, table("Year|Rate", dates, noise(20)))
    assert (found.target, found.series.dates[-1]) == (
        date(2026, 1, 1),
        date(2025, 1, 1),
    )


def test_a_weekly_series_only_has_one_day_of_the_week():
    mondays = days(20, date(2026, 12, 21), 7)
    for day, expected in (("January 4", True), ("January 5", False)):
        asked = question(f"What will the price of ACME be on {day}, 2027?")
        found = search(asked, table("Date|Price", mondays, noise(20)))
        assert isinstance(found, Found) is expected
        assert expected or found == series.NO_DATE


def test_one_month_of_every_three():
    dates = [day.strftime("%b %Y") for day in months(60, month=9)[::3]]
    for month, expected in (("December 2026", True), ("November 2026", False)):
        asked = question(f"What will the ACME rate be for {month}?")
        found = search(asked, table("Month|Rate", dates, noise(20)))
        assert isinstance(found, Found) is expected
        assert expected or found == series.NO_DATE


def test_one_year_of_every_five():
    dates = range(2020, 1920, -5)
    for year, expected in ((2030, True), (2027, False)):
        asked = question(f"What will the ACME rate be in {year}?")
        found = search(asked, table("Year|Rate", dates, noise(20)))
        assert isinstance(found, Found) is expected


def test_a_table_with_many_values_for_each_date():
    dates = [day for day in days(20) for _ in range(3)]
    found = search(question(CLOSE), table("Date|Close", dates, noise(60)))
    assert evaluate(found.series, found.target, question(CLOSE)).reason == SAME_DATE
    years = [year for year in range(2025, 2005, -1) for _ in range(3)]
    asked = question("What will the ACME rate be in 2026?")
    assert search(asked, table("Year|Rate", years, noise(60))) == series.NO_DATE


@pytest.mark.parametrize("step", [2, 3, 4, 10, 14, 27, 32, 60, 91])
def test_series_with_another_calendar(step):
    odd = table("Date|Close", days(20, step=step), noise(20))
    # Also if the day of the question would be the next one, or the same day of the week.
    last = date(2026, 12, 24)
    for target in (last + timedelta(step), last + timedelta(14), date(2027, 1, 4)):
        asked = question(f"What will ACME close at on {target:%B %d, %Y}?")
        assert search(asked, odd) == series.NO_DATE


def test_the_name_of_a_subquestion_can_have_the_date():
    dates = [day.strftime("%b %Y") for day in months(20)]
    asked = question("What will the ACME rate be in these months?", option="Jan-27")
    assert search(asked, table("Month|Rate", dates, noise(20))).target == date(
        2027, 1, 1
    )


def test_a_discrete_question():
    assert isinstance(search(question(CLOSE, "discrete"), good()), Found)


# ----------------------------------------------------------- questions without a series


@pytest.mark.parametrize(
    "words",
    (
        "highest,lowest,maximum,minimum,max,min,peak,record,range,change,changed,"
        "increase,decrease,difference,differ,gain,gains,loss,losses,rise,rises,fall,"
        "falls,drop,drops,grow,growth,exceed,exceeds,outperform,return,returns,add,adds,"
        "added,more,less,fewer,than,between,minus,versus,vs,spread,gap,margin,lead,ratio,"
        "sum,combined,cumulative,before,until,through,since,compared,week of,days,times,"
        "Highest"
    ).split(","),
)
def test_questions_that_ask_for_something_else(words):
    title = f"What will be the {words} ACME price on January 4, 2027?"
    assert search(question(title), good()) == series.OTHER


def test_a_spread_that_is_a_series():
    asked = question("What will be the ACME option-adjusted spread on January 4, 2027?")
    found = search(asked, good("Date|Value"), title="ACME Option-Adjusted Spread")
    assert isinstance(found, Found)


@pytest.mark.parametrize(
    "title",
    [
        "What will ACME close at?",
        "What will ACME close at on January 4?",
        "What will ACME close at in January 2027?",
        "What will ACME close at in 2027?",
        "What will ACME close at on January 4, 2027 or January 5, 2027?",
        "What will ACME close at on January 4, 2027, the start of Q1 2027?",
        "What will ACME close at on January 4–5, 2027?",
        "What will ACME close at in December and on January 4, 2027?",
        "What will ACME close at on February 30, 2027?",
    ],
)
def test_questions_without_one_clear_date(title):
    assert search(question(title), good()) == series.NO_DATE


def test_the_fewest_values():
    asked = question(CLOSE)
    assert isinstance(search(asked, good(count=13)), Found)
    assert search(asked, good(count=12)) == series.NO_TABLE
    # A date without its value does not count.
    values = ["", *noise(12)]
    assert search(asked, table("Date|Close", days(13), values)) == series.NO_TABLE


def test_without_tables():
    assert search(question(CLOSE)) == series.NO_TABLE
    assert find(question(CLOSE), [], TODAY) == series.NO_TABLE


def test_two_columns_of_dates():
    both = table("Date|Published|Close", days(20), days(20), noise(20))
    assert search(question(CLOSE), both) == series.NO_TABLE


# ------------------------------------------------------------------------ the columns


def prices(*names: str) -> Table:
    values = [noise(20, 40.0 + n) for n in range(len(names))]
    return table("|".join(("Date", *names)), days(20), *values)


def test_the_title_names_the_column():
    names = ("Open", "High", "Low", "Close*", "Adj Close**", "Volume")
    for title in (
        "What will be the closing price of ACME on January 4, 2027?",
        "What will ACME close at on January 4, 2027?",
        "Where will ACME have closed on January 4, 2027?",
    ):
        found = search(question(title), prices(*names))
        assert found.series.source == "http://a.com/acme Close*"
        assert found.series.values == tuple(reversed(noise(20, 43.0)))


def test_the_column_with_more_words_of_the_title():
    asked = question("What will the adj close of ACME be on January 4, 2027?")
    found = search(asked, prices("Close", "Adj Close"))
    assert found.series.source.endswith("Adj Close")


def test_two_columns_that_could_be_the_right_one():
    asked = question("What will the price of ACME be on January 4, 2027?")
    assert search(asked, prices("Value", "Close")) == series.SEVERAL
    assert search(asked, prices("", "Close")) == series.SEVERAL
    # The names of the other columns have nothing to do with the question.
    for names in (("Open", "High", "Close"), ("Close",), ("Close", "Price ($)")):
        found = search(asked, prices(*names))
        assert found.series.source == f"http://a.com/acme {names[-1]}"


def test_a_column_that_the_rules_of_the_question_name():
    """Only the rules say that the rate is adjusted, and the table has both."""
    asked = question("What will the ACME rate be on January 4, 2027?", unit="%")
    both = prices("ACME rate", "Adjusted rate")
    assert search(asked, both).series.source.endswith(" ACME rate")
    asked.fine_print = "We will use the adjusted rate."
    assert search(asked, both) == series.SEVERAL
    assert isinstance(search(asked, prices("Adjusted rate")), Found)


def test_two_tables_with_the_same_name():
    first, second = good(), table("Date|Close", days(20), noise(20, 51.0))
    assert search(question(CLOSE), first, second) == series.SEVERAL


def test_the_same_series_in_two_pages():
    """It is not a doubt, and the page with more values is better."""
    short = Source("http://a.com/", "ACME", (good(count=20),))
    long = Source("http://b.com/", "ACME", (good(count=40),))
    for sources in ([short, long], [long, short]):
        found = find(question(CLOSE), sources, TODAY)
        assert found.series.source == "http://b.com/ Close"
        assert len(found.series.values) == 40


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("the 10-year Treasury yield", "10 Yr"),
        ("the 10Y Treasury yield", "10 Yr"),
        ("the 2-year Treasury yield", "2 Yr"),
        ("the 3-month Treasury yield", "3 Mo"),
        ("the 3 year Treasury yield", "3 Yr"),
        ("the UST 30Y yield", "30 Yr"),
        ("the 5-year Treasury yield", series.UNRELATED),
        ("the 5-month Treasury yield", series.UNRELATED),
        ("the Treasury yield", series.UNRELATED),
    ],
)
def test_columns_with_a_length_of_time(title, expected):
    # The day of the question is not one of these lengths.
    asked = question(f"What will be {title} on February 2, 2027?", unit="%")
    rates = prices("1 Mo", "1.5 Month", "3 Mo", "2 Yr", "3 Yr", "10 Yr", "30 Yr")
    found = search(asked, rates, title="Daily Treasury Yield Curve Rates")
    if isinstance(found, Found):
        found = found.series.source.removeprefix("http://a.com/acme ")
    assert found == expected


# ------------------------------------------------------------- is it what it looks like?


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("ACME", True),
        ("Prices of acme and others", True),
        ("Our page", False),
        ("In 2027", False),
        ("", False),
    ],
)
def test_the_page_says_that_it_is_about_the_question(words, expected):
    """The words of the question are in the name of the column, the title of the table,
    the title of the page or its address."""
    for source in (
        Source("http://a.com/", words, (good(),)),
        Source("http://a.com/", "", (good(title=words),)),
        Source(f"http://a.com/{words.replace(' ', '-')}.csv", "", (good(),)),
    ):
        found = find(question(CLOSE), [source], TODAY)
        assert isinstance(found, Found) is expected
        assert expected or found == series.UNRELATED


def test_every_word_that_tells_a_series_from_others():
    asked = question("What will the ACME anvil price index be on January 4, 2027?")
    tables = (good("Date|Value"),)
    for page in ("ACME price index", "Anvil price index", "ACME anvils"):
        found = find(asked, [Source("http://a.com/", page, tables)], TODAY)
        assert found == series.UNRELATED
    # A page can leave out some general words, but not half of them all.
    for page in ("ACME anvil index", "The price of anvils at ACME"):
        found = find(asked, [Source("http://a.com/", page, tables)], TODAY)
        assert isinstance(found, Found)


@pytest.mark.parametrize("name", ["Open", "High", "Volume", "Visits", "Close 2", "Adj"])
def test_a_column_with_another_name(name):
    """Although it is the only one, and the page is about the question."""
    assert search(question(CLOSE), good(f"Date|{name}")) == series.UNRELATED


def test_a_column_with_words_of_its_page():
    asked = question("What will the ACME Rate of Orders (ARO) be on January 4, 2027?")
    page = "ACME Rate of Orders (ARO) and visits"
    assert isinstance(search(asked, good("Date|Orders"), title=page), Found)
    assert isinstance(search(asked, good("Date|ARO"), title=page), Found)
    assert search(asked, good("Date|Volume"), title=page) == series.UNRELATED


@pytest.mark.parametrize("name", ["", "Value", "Price", "Last Price", "Close", "Level"])
def test_a_column_with_a_general_name(name):
    asked = question("What will ACME cost on January 4, 2027?")
    assert isinstance(search(asked, good(f"Date|{name}"), title="ACME cost"), Found)


def test_a_column_with_the_name_of_the_unit():
    asked = question("What will ACME sell on January 4, 2027?", unit="barrels")
    found = search(asked, good("Date|Barrels"), title="What ACME will sell")
    assert isinstance(found, Found)


def test_a_column_with_the_name_of_the_date():
    assert search(question(CLOSE), good("Date|2027")) == series.UNRELATED
    found = search(question(CLOSE), prices("2027", "Close"))
    assert found.series.source.endswith(" Close")
    # It is not a reason to choose one of several.
    asked = question("What will ACME cost on January 4, 2027?")
    page = "ACME cost in January and February"
    assert search(asked, prices("January", "February"), title=page) == series.SEVERAL


@pytest.mark.parametrize(
    "other",
    (
        "core,real,nominal,adjusted,unadjusted,average,mean,median,change,growth,monthly,"
        "annual,annualized,yearly,YoY,m/m,ratio,futures,forecast,projected,estimate,"
        "estimated,cumulative,previous,revised,net,gross,cash,classic,men,women,black,"
        "youth,teenagers,UK,euro area,South Korea,Texas,New York,North Dakota,12-month,"
        "1 yr,daily,weekly,quarterly,per capita,U-6,U3,insured,long-term,short-term,"
        "preliminary,initial,continuing,continued,headline,nonfarm,private"
    ).split(","),
)
def test_words_that_make_it_another_series(other):
    asked = question(CLOSE)
    assert search(asked, good(title=f"{other} ACME")) == series.UNRELATED
    assert search(asked, good(), title=f"ACME, {other}") == series.UNRELATED
    # Unless the question also says it.
    asked.fine_print = f"We will look at the {other} value."
    assert isinstance(search(asked, good(title=f"{other} ACME")), Found)


def test_the_same_word_with_and_without_a_hyphen():
    asked = question("What will long term ACME close at on January 4, 2027?")
    assert isinstance(search(asked, good(), title="Long-Term ACME"), Found)
    assert search(asked, good(), title="Short-Term ACME") == series.UNRELATED


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        ("Daily Treasury Par Yield Curve Rates", True),
        ("Daily Treasury Par Real Yield Curve Rates", False),
        ("Daily Treasury Long-Term Yield Rates", False),
        ("Average Daily Treasury Yield", False),
        ("Treasury Yield, Daily Change", False),
    ],
)
def test_the_official_page_of_the_bond_yields(page, expected):
    """Its name has the word "daily", but it does not make it another series."""
    asked = question("What will be the 10-year Treasury yield on January 4, 2027?")
    found = search(asked, prices("2 Yr", "10 Yr"), title=page)
    assert isinstance(found, Found) is expected
    assert expected or found == series.UNRELATED


def test_real_time_is_not_another_series():
    assert isinstance(search(question(CLOSE), good(), title="ACME in real-time"), Found)


@pytest.mark.parametrize(
    ("unit", "name", "expected"),
    [
        ("$", "Close", True),
        ("$", "Close ($)", True),
        ("$", "Close (USD)", True),
        ("US dollars", "Close, $", True),
        ("$", "Close (MXN)", False),
        ("$", "Close %", False),
        ("%", "Close (percent)", True),
        ("%", "Close (basis points)", False),
        (None, "Close (EUR)", True),
        ("$", "Close ($ million)", False),
        ("$ million", "Close ($ million)", True),
        ("$ million", "Close ($)", False),
        ("million $", "Close, millions of dollars", True),
        ("$ million", "Close ($ thousand)", False),
        (None, "Close (billions)", False),
        ("bn", "Close (billions)", True),
        ("trillion", "Close (tn)", True),
    ],
)
def test_a_table_with_another_unit(unit, name, expected):
    asked = question(CLOSE, unit=unit)
    for options in ({"names": f"Date|{name}"}, {"title": name}):
        found = search(asked, good(**options))
        assert isinstance(found, Found) is expected
        assert expected or found == series.OTHER_UNIT


@pytest.mark.parametrize(
    ("sign", "names"),
    {
        "€": "eur euro euros",
        "£": "gbp sterling",
        "¥": "jpy yen",
        "$": "usd dollar",
        "%": "percent pct",
        "": "",
    }.items(),
)
def test_the_signs_in_the_cells(sign, names):
    prices = [f"{sign}{value}" if sign != "%" else f"{value}%" for value in noise(20)]
    cells = table("Date|Close", days(20), prices)
    for unit in ("€", "£", "¥", "$", "%", *names.split(), "mxn", "rmb"):
        found = search(question(CLOSE, unit=unit), cells)
        same = not sign or unit in (sign, *names.split())
        assert isinstance(found, Found) is same
        assert same or found == series.OTHER_UNIT


def test_natural_gas_is_not_sold_in_millions():
    asked = question("What will the ACME gas price be on January 4, 2027?")
    page = "ACME gas price (Dollars per Million Btu)"
    assert isinstance(search(asked, good("Date|Price"), title=page), Found)


def test_a_size_in_the_title_of_the_question():
    asked = question("How many million users will ACME have on January 4, 2027?")
    named = {"title": "ACME users"}
    assert search(asked, good("Date|Users"), **named) == series.OTHER_UNIT
    assert isinstance(search(asked, good("Date|Users (millions)"), **named), Found)


# ------------------------------------------------------------------------- the numbers


@pytest.mark.parametrize(
    ("write", "expected"),
    [
        (lambda n: f"{n:,.2f}", True),
        (lambda n: f"$ {n:.2f}", True),
        (lambda n: f"{n:.2f} %", True),
        (lambda n: f"+{n:.2f}", True),
        (lambda n: f"{n:e}", True),
        (lambda n: f"{n:.1f} million", False),
        (lambda n: f"{n:.1f}M", False),
        (lambda n: f"{n:.1f}".replace(".", ","), False),
        (lambda n: f"{n:.1f}*", False),
        (lambda n: f"{n:.0f}-{n + 1:.0f}", False),
    ],
)
def test_the_ways_to_write_a_number(write, expected):
    values = [1000 * n for n in noise(20)]
    asked = question(CLOSE, unit=None, limits=(0, 100_000))
    found = search(asked, table("Date|Close", days(20), map(write, values)))
    if expected:
        assert found.series.values == pytest.approx(list(reversed(values)), rel=1e-6)
    else:
        assert found == series.NO_TABLE


def test_one_cell_with_something_else():
    """If one of them says "5.2 million", nobody can tell what the others mean."""
    values = list(map(str, noise(20)))
    values[7] = "5.2 million"
    found = search(question(CLOSE), table("Date|Close", days(20), values))
    assert found == series.NO_TABLE


def test_negative_numbers():
    written = ["-1.5", "−2", "- 3", *["4"] * 17]
    found = search(question(CLOSE), table("Date|Close", days(20), written))
    assert found.series.values[-3:] == (-3, -2, -1.5)


def test_rows_without_a_value_or_without_a_date():
    dates = [str(day) for day in days(20)]
    values = [str(value) for value in noise(20)]
    values[3], values[5], values[7] = "", "N/A", "."
    dates[9] = "Total"
    found = search(question(CLOSE), table("Date|Close", dates, values))
    assert len(found.series.values) == 16


@pytest.mark.parametrize(("notes", "expected"), [(5, True), (6, False)])
def test_a_column_of_dates_can_have_a_few_notes(notes, expected):
    dates = [*days(20), *["Total"] * notes]
    found = search(question(CLOSE), table("Date|Close", dates, noise(20 + notes)))
    assert isinstance(found, Found) is expected
    assert expected or found == series.NO_TABLE


def test_values_that_are_not_final_do_not_count():
    dates = days(30, date(2027, 1, 5))  # some of them are only forecasts
    found = search(question(CLOSE), table("Date|Close", dates, noise(30)))
    assert found.series.dates[-1] == date(2026, 12, 24)
    written = [day.strftime("%B %Y") for day in months(20, 2026, 12)]
    asked = question("What will the ACME rate be in January 2027?")
    found = search(asked, table("Month|Rate", written, noise(20)))
    assert found.series.dates[-1] == date(2026, 11, 1)
    found = search(
        asked, table("Month|Rate", written, noise(20)), today=date(2027, 1, 1)
    )
    assert found.series.dates[-1] == date(2026, 12, 1)


# --------------------------------------------------------------- what the motor needs


@pytest.mark.parametrize(
    ("title", "unit", "kind"),
    [
        ("What will ACME close at", "$", Kind.PRICE),
        ("What will be the ACME/MXN exchange rate", "MXN", Kind.PRICE),
        ("What will the ACME yield close at", "%", Kind.PERCENTAGE),
        ("What will the ACME yield close at", "points", Kind.RATE),
        ("What will the unemployment rate at ACME be", None, Kind.RATE),
        ("What percentage will ACME have", None, Kind.PERCENTAGE),
        ("What will be the approval of ACME", None, Kind.PERCENTAGE),
        ("What will the ACME index be", None, Kind.INDEX),
        ("How many users will ACME have", "users", Kind.COUNT),
        ("What will be the level of ACME", "m", Kind.OTHER),
    ],
)
def test_what_a_series_measures(title, unit, kind):
    asked = question(f"{title} on January 4, 2027?", unit=unit)
    assert search(asked, good("Date|Value"), title=title).series.kind == kind


def test_the_signs_of_the_cells_say_what_it_measures():
    asked = question("What will ACME have on January 4, 2027?", unit=None)
    cells = table("Date|Value", days(20), [f"{value} %" for value in noise(20)])
    found = search(asked, cells, title="ACME").series
    assert (found.kind, found.unit) == (Kind.PERCENTAGE, "%")


@pytest.mark.parametrize(
    ("unit", "name", "title", "expected"),
    [
        ("$", "Close (USD)", CLOSE, "$"),
        (None, "Close (MXN)", CLOSE, "MXN"),
        (None, "Close $", CLOSE, "$"),
        (None, "Close", CLOSE, ""),
        (None, "Close", "What will the ACME index be on January 4, 2027?", "points"),
    ],
)
def test_the_unit(unit, name, title, expected):
    found = search(question(title, unit=unit), good(f"Date|{name}"), title="ACME index")
    assert found.series.unit == expected


@pytest.mark.parametrize(
    "title",
    [
        "How many passengers will ACME have on January 4, 2027?",
        "How many visitor arrivals will ACME have on January 4, 2027?",
        "How much will it rain at ACME on January 4, 2027?",
        "What will be the ACME temperature on January 4, 2027?",
    ],
)
def test_seasons_by_their_words(title):
    assert search(question(title), good("Date|Value"), title=title).series.seasonal


def test_a_season_that_only_the_page_says():
    asked = question("What will ACME have on January 4, 2027?")
    assert not search(asked, good(), title="ACME, by day").series.seasonal
    assert search(asked, good(), title="ACME, travelers by day").series.seasonal
    named = good(title="Travelers by day")
    assert search(asked, named, title="ACME").series.seasonal


def waves(count: int, length: int) -> list[float]:
    return [value / 10 + 5 * (n % length == 0) for n, value in enumerate(noise(count))]


@pytest.mark.parametrize(
    ("dates", "length", "when"),
    [
        (days(60), 7, "on January 4, 2027"),
        (days(260, date(2026, 12, 21), 7), 52, "on January 4, 2027"),
        (months(60), 12, "in January 2027"),
    ],
    ids=["week", "weeks of a year", "months of a year"],
)
def test_seasons_by_their_numbers(dates, length, when):
    asked = question(f"What will be the ACME value {when}?")
    seasonal = table("Date|Value", dates, waves(len(dates), length))
    assert search(asked, seasonal).series.seasonal
    plain = table("Date|Value", dates, noise(len(dates)))
    assert not search(asked, plain).series.seasonal
    # With so few values, nobody can tell.
    few = table("Date|Value", dates[: 3 * length], waves(3 * length, length))
    assert not search(asked, few).series.seasonal


def test_a_week_without_weekends_is_not_a_season():
    dates = [day for day in days(200) if day.weekday() < 5]
    found = search(question(CLOSE), table("Date|Close", dates, waves(len(dates), 7)))
    assert not found.series.seasonal


def test_a_series_that_never_changes_has_no_season():
    flat = table("Date|Close", days(60), [5] * 60)
    assert not search(question(CLOSE), flat).series.seasonal


# ---------------------------------------------------------------- the dates of a title


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("on August 17, 2026?", {Period.DAY: ["2026-08-17"]}),
        ("on Aug. 17th 2026", {Period.DAY: ["2026-08-17"]}),
        ("on Monday, 17 August 2026", {Period.DAY: ["2026-08-17"]}),
        ("by 2026-08-17.", {Period.DAY: ["2026-08-17"]}),
        ("in August 2026", {Period.MONTH: ["2026-08-01"]}),
        ("(Sep-25)", {Period.MONTH: ["2025-09-01"]}),
        ("in Q3 2026", {Period.QUARTER: ["2026-07-01"]}),
        ("in 2026 Q4", {Period.QUARTER: ["2026-10-01"]}),
        ("third quarter 2026", {Period.QUARTER: ["2026-07-01"]}),
        ("in 2026", {Period.YEAR: ["2026-01-01"]}),
        ("May 2026, as of 3 June 2026", {Period.DAY: ["2026-06-03"], Period.MONTH: ["2026-05-01"]}),
        ("how many may come in 2026", {Period.YEAR: ["2026-01-01"]}),
        ("in May or June 2026", {}),
        ("(Dec 21 - Jan 1)", {}),
        ("in 2026/27 or 2026-2027", {}),
        ("12026 or 20261", {}),
        ("the Russell 2000 in 2026", {Period.YEAR: ["2026-01-01"]}),
        ("nothing", {}),
    ],
)  # fmt: skip
def test_the_dates_of_a_title(title, expected):
    found = {
        period: [str(day) for day in dates] for period, dates in moments(title).items()
    }
    assert found == expected


def test_reasons_are_fixed_phrases():
    assert len(set(series.REASONS)) == 6
