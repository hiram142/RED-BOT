"""Checks the official yields of the Treasury with closed questions, on the real file.

For each question, the bot looks for a series as if it answered some days before the date
that the question asks about. A series is right if it is about that date and its source
has the number that decided the question. The goal of phase 2 is that none is wrong. It
needs no key and asks no AI model.
"""

import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from red_bot.quiet import hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from forecasting_tools.data_models.questions import NumericQuestion

from red_bot import treasury
from red_bot.research import links
from red_bot.web import Unread, Web

BEFORE = timedelta(10)  # when the bot answers, before the date of the question

FRED = "https://fred.stlouisfed.org/series"
YIELD = (
    "Market Yield on U.S. Treasury Securities at {} Constant Maturity, Quoted on an "
    "Investment Basis"
)
BILL = "{} Treasury Bill Secondary Market Rate, Discount Basis"
CORPORATE = (
    "Moody's Seasoned {} Corporate Bond Yield Relative to Yield on 10-Year Treasury "
    "Constant Maturity"
)

# What questions of 2026 asked about a series of FRED. Its code, its name, the date and,
# only if the file of the Treasury has it, the number that decided the question.
SERIES = f"""
43185 | DGS1MO | {YIELD.format("1-Month")} | 2026-04-22 | 3.68
42403 | DGS6MO | {YIELD.format("6-Month")} | 2026-03-11 | 3.68
43376 | DGS1 | {YIELD.format("1-Year")} | 2026-05-14 | 3.79
43419 | DGS2 | {YIELD.format("2-Year")} | 2026-05-14 | 4.00
42993 | DGS5 | {YIELD.format("5-Year")} | 2026-04-08 | 3.92
42978 | DGS10 | {YIELD.format("10-Year")} | 2026-04-09 | 4.29
43193 | DGS30 | {YIELD.format("30-Year")} | 2026-04-23 | 4.92
42709 | DFII5 | {YIELD.format("5-Year")}, Inflation-Indexed | 2026-03-24 |
42407 | DFII20 | {YIELD.format("20-Year")}, Inflation-Indexed | 2026-03-10 |
42165 | DFII30 | {YIELD.format("30-Year")}, Inflation-Indexed | 2026-02-25 |
43423 | DFII30 | {YIELD.format("30-Year")}, Inflation-Indexed | 2026-05-14 |
42992 | DTB4WK | {BILL.format("4-Week")} | 2026-04-09 |
43406 | DTB4WK | {BILL.format("4-Week")} | 2026-05-13 |
43390 | DTB3 | {BILL.format("3-Month")} | 2026-05-14 |
42392 | DTB6 | {BILL.format("6-Month")} | 2026-03-12 |
42163 | DTB1YR | {BILL.format("1-Year")} | 2026-02-26 |
43375 | DTB1YR | {BILL.format("1-Year")} | 2026-05-14 |
42716 | AAA10Y | {CORPORATE.format("Aaa")} | 2026-03-26 |
42669 | BAA10Y | {CORPORATE.format("Baa")} | 2026-03-26 |
42385 | T10YFF | 10-Year Treasury Constant Maturity Minus Federal Funds Rate | 2026-03-12 |
42985 | BAMLC4A0C710YEY | ICE BofA 7-10 Year US Corporate Index Effective Yield | 2026-04-08 |
""".strip().splitlines()
OF_A_SERIES = (
    "Resolves to the value found on the FRED API for the series {code} once the data is "
    "published. The API endpoint is "
    "`https://api.stlouisfed.org/fred/series/observations?series_id={code}`."
)

# "The ending value of the UST 10Y Yield for these biweekly periods" of each quarter.
PERIODS = """
41221 | Q1 2026 | Jan 5 - Jan 16 | 2026-01-16 | 4.24
41221 | Q1 2026 | Jan 19 - Jan 30 | 2026-01-30 | 4.26
41221 | Q1 2026 | Mar 2 - Mar 13 | 2026-03-13 | 4.28
42353 | Q1 2026 | Mar 16 - Mar 27 | 2026-03-27 | 4.44
43034 | Q2 2026 | Apr 20 - May 1 | 2026-05-01 | 4.39
43034 | Q2 2026 | May 4 - May 15 | 2026-05-15 | 4.59
43034 | Q2 2026 | May 18 - May 29 | 2026-05-29 | 4.45
43645 | Q2 2026 | Jun 1 - Jun 12 | 2026-06-12 | 4.48
43905 | Q2 2026 | Jun 15 - Jun 26 | 2026-06-26 | 4.40
44531 | Q3 2026 | Aug 10 - Aug 21 | 2026-08-21 | 4.74
44531 | Q3 2026 | Sep 7 - Sep 18 | 2026-09-18 | 5.01
""".strip().splitlines()
# Metaculus decided this one with the number of the day before. For June 26, the Treasury
# and the H.15 release of the Federal Reserve have 4.38.
OF_THE_DAY_BEFORE = {43905}
OF_A_PERIOD = (
    "Each subquestion will resolve as the last available daily value of the U.S. Treasury "
    f"Securities at 10-Year Constant Maturity published on the [FRED website]({FRED}/"
    "DGS10) for the final calendar day of the corresponding biweekly period."
)


@dataclass(frozen=True)
class Closed:
    post: int
    title: str
    rules: str  # only the part that says where the number comes from
    day: date
    value: str  # that decided it, or nothing if the file does not have it


def closed_questions() -> list[Closed]:
    found = []
    for line in SERIES:
        post, code, name, day, value = (part.strip() for part in line.split("|"))
        title = f'What will be the value of "{name}" on {day}?'
        rules = OF_A_SERIES.format(code=code)
        found.append(Closed(int(post), title, rules, date.fromisoformat(day), value))
    for line in PERIODS:
        post, quarter, period, day, value = (part.strip() for part in line.split("|"))
        title = (
            "What will be the ending value of the UST 10Y Yield for these biweekly "
            f"periods of {quarter}? ({period})"
        )
        day = date.fromisoformat(day)
        found.append(Closed(int(post), title, OF_A_PERIOD, day, value))
    return found + [
        Closed(
            44068,
            "What will the 10-year U.S. Treasury constant maturity yield be on June 25, "
            "2026?",
            "The 10-year U.S. Treasury constant maturity yield (FRED series DGS10) for "
            f"June 25, 2026, in percent, at {FRED}/DGS10. If FRED is unavailable, the "
            "same figure of https://www.federalreserve.gov/releases/h15/ will be used.",
            date(2026, 6, 25),
            "4.40",
        ),
        Closed(
            44574,
            "What will the U.S. 10-year Treasury constant maturity yield (DGS10) be on "
            "July 23, 2026?",
            f"The daily value of the series DGS10 on FRED, available at {FRED}/DGS10. If "
            "FRED is unavailable, the same value from the H.15 release "
            "(https://www.federalreserve.gov/releases/h15/) may be used.",
            date(2026, 7, 23),
            "4.71",
        ),
        Closed(
            45125,
            "What will the US 10-year Treasury par yield be at the close on Thursday, "
            "August 20, 2026?",
            'The Daily Treasury Par Yield Curve Rate for the "10 Yr" maturity, at '
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            "TextView?type=daily_treasury_yield_curve&field_tdr_date_value_month=202608 "
            f". Without it, the value of DGS10 at {FRED}/DGS10 instead.",
            date(2026, 8, 20),
            "4.69",
        ),
        *(
            Closed(
                post,
                f"What will be the NOB spread on August {day}, 2026?",
                "The difference, in basis points, between the yield on 30-Year U.S. "
                f"Treasury Securities presented by FRED at [DGS30]({FRED}/DGS30) and the "
                f"yield on 10-Year U.S. Treasury Securities at [DGS10]({FRED}/DGS10).",
                date(2026, 8, day),
                "",
            )
            for post, day in ((44719, 14), (44943, 31))
        ),
    ]


RIGHT = "right"
WRONG = "WRONG"
MISSED = "missed, although the file has it"
NONE = "no series, as it should be"


def question_of(closed: Closed) -> NumericQuestion:
    return NumericQuestion(
        question_text=closed.title,
        resolution_criteria=closed.rules,
        lower_bound=0,
        upper_bound=10,
        open_lower_bound=True,
        open_upper_bound=True,
    )


def check(closed: Closed, web: Web) -> str:
    question, today = question_of(closed), closed.day - BEFORE
    names = treasury.named(question)
    yields = treasury.look(names, web, today) if names else None
    found = treasury.find_series(question, links(question), yields, today)
    if isinstance(found, str):
        return MISSED if closed.value else NONE
    used = closed.day - timedelta(closed.post in OF_THE_DAY_BEFORE)
    newest = treasury.look(names, web, used).table.rows[1]
    right = found.target == closed.day and newest == (str(used), closed.value)
    return RIGHT if right else WRONG


def main() -> int:
    web, count = Web(), Counter()
    try:
        for closed in closed_questions():
            result = check(closed, web)
            count[result] += 1
            print(f"{closed.post}  {closed.day}  {result}")
    except Unread as reason:
        print(f"The file of the Treasury was not read: {reason}")
        return 1
    lines = [
        "## The official yields in closed questions of 2026",
        "\n".join(f"- {count[name]}: {name}" for name in (RIGHT, WRONG, MISSED, NONE)),
    ]
    print("\n" + (summary := "\n\n".join(lines)))
    if file := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(file).write_text(summary + "\n")
    return int(count[WRONG] + count[MISSED] > 0)


if __name__ == "__main__":
    sys.exit(main())
