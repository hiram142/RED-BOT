"""Trial: made-up questions that cite real official pages. What does the bot find?"""

import re
import sys
from datetime import UTC, date, datetime

sys.path.insert(0, "tests")
from fake_site import post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot import pages
from red_bot.research import study
from red_bot.web import Unread, Web

CSV = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv"
HTML = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value_month=202612"
CASES = [
    ("What will be the 10-year US Treasury yield on January 15, 2027?", "%", CSV, (3.0, 6.0)),
    ("What will be the 2-year US Treasury yield on January 15, 2027?", "%", CSV, (3.0, 6.0)),
    ("What will be the 10-year US Treasury yield on January 15, 2027?", "%", HTML, (3.0, 6.0)),
    ("What will be the average US 30-year fixed mortgage rate on January 14, 2027?", "%", "https://www.freddiemac.com/pmms/docs/PMMS_history.csv", (4.0, 9.0)),
    ("What will be the Europe Brent spot price on January 11, 2027?", "$", "https://www.eia.gov/dnav/pet/hist/RBRTED.htm", (40.0, 120.0)),
]


def main() -> None:
    web = Web()
    for title, unit, address, limits in CASES:
        raw = post(1, "numeric", limits=limits)
        raw["title"] = raw["question"]["title"] = title
        raw["question"] |= {"unit": unit, "resolution_criteria": f"According to {address}", "fine_print": ""}
        asked = DataOrganizer.get_question_from_post_json(raw)
        found = study(asked, web, datetime.now(UTC).date())
        print("\n##", title, "\n  ", address[:100], "\n  ", found.notes, "\n  ", found.series, found.kind, found.motor)
        print(found.text[:900])
    page = web.read(HTML)
    print("\nHTML of the Treasury:", len(page.text), "characters,", len(re.findall("<table", page.text)), "tables")
    for place in re.finditer("<table|usa-table|view-content|views-table", page.text):
        print("   ", place.start(), page.text[place.start() : place.start() + 160].replace("\n", " "))
    document = pages.read(page)
    print(document.title, [b for b in document.blocks][:12])


if __name__ == "__main__":
    main()
