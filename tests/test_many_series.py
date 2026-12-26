"""Every question against the page of every other one.

A series that is not the right one is the worst mistake, so these questions come in
groups that are easy to confuse. The titles look like real ones, and the values are
invented.
"""

from datetime import date

import pytest
from test_series import days, months, noise, question, table

from red_bot.pages import Table
from red_bot.series import Found, Source, find

TODAY = date(2026, 12, 25)
DAY, MONTH, QUARTER = "on January 15, 2027?", "in January 2027?", "in Q1 2027?"
WORKING = [day for day in days(60) if day.weekday() < 5]

# What the question asks, its unit, the title of the right page and its column.
MANY = """
the 10-year US Treasury yield | % | Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity | Yield
the UST 2Y yield | % | Market Yield on U.S. Treasury Securities at 2-Year Constant Maturity | Yield
the 10-year US Treasury real yield | % | Market Yield on U.S. Treasury Securities at 10-Year, Real | Real yield
the 5-year breakeven inflation rate | % | 5-Year Breakeven Inflation Rate | Rate
the 10-year breakeven inflation rate | % | 10-Year Breakeven Inflation Rate | Rate
the average US 30-year fixed mortgage rate | % | 30-Year Fixed Rate Mortgage Average in the United States | Rate
the average US 15-year fixed mortgage rate | % | 15-Year Fixed Rate Mortgage Average in the United States | Rate
the SOFR | % | Secured Overnight Financing Rate (SOFR) | Rate
the effective federal funds rate | % | Federal Funds Effective Rate | Rate
the ICE BofA US High Yield Index Option-Adjusted Spread | % | ICE BofA US High Yield Index Option-Adjusted Spread | Value
the ICE BofA BBB US Corporate Index Option-Adjusted Spread | % | ICE BofA BBB US Corporate Index Option-Adjusted Spread | Value
the closing value of the S&P 500 | | S&P 500 (^GSPC) Historical Data | Close
the closing value of the Nasdaq Composite | | NASDAQ Composite (^IXIC) Historical Data | Close
the closing value of the Nasdaq 100 | | NASDAQ 100 (^NDX) Historical Data | Close
the closing value of the Russell 2000 | | Russell 2000 Index (^RUT) Historical Data | Close
the closing value of the Russell 1000 | | Russell 1000 (^RUI) Historical Data | Close
the closing value of the KOSPI | | KOSPI Composite Index (^KS11) Historical Data | Close
the closing value of the KOSDAQ | | KOSDAQ Composite Index (^KQ11) Historical Data | Close
the closing price of NVIDIA (NVDA) | $ | NVIDIA Corporation (NVDA) Stock Historical Prices & Data | Close
the closing price of AMD | $ | Advanced Micro Devices, Inc. (AMD) Stock Historical Prices & Data | Close
the closing price of Alphabet (GOOG) | $ | Alphabet Inc. (GOOG) Stock Historical Prices & Data | Close
the closing price of Alphabet (GOOGL) | $ | Alphabet Inc. (GOOGL) Stock Historical Prices & Data | Close
the price of Ethereum | $ | Ethereum USD (ETH-USD) Price History | Close
the price of Ethereum Classic | $ | Ethereum Classic USD (ETC-USD) Price History | Close
the price of Bitcoin | $ | Bitcoin USD (BTC-USD) Price History | Close
the price of Bitcoin Cash | $ | Bitcoin Cash USD (BCH-USD) Price History | Close
the price of gold per ounce | $ | Gold Price per Ounce | Price
the price of silver per ounce | $ | Silver Price per Ounce | Price
the price of Brent crude oil | $ | Europe Brent Spot Price FOB (Dollars per Barrel) | Price
the price of WTI crude oil | $ | Cushing, OK WTI Spot Price FOB (Dollars per Barrel) | Price
the Henry Hub natural gas spot price | $ | Henry Hub Natural Gas Spot Price (Dollars per Million Btu) | Price
the average price of regular gasoline in the US | $ | U.S. Regular Retail Gasoline Average Prices (Dollars per Gallon) | Price
the average price of premium gasoline in the US | $ | U.S. Premium Retail Gasoline Average Prices (Dollars per Gallon) | Price
the average price of diesel in the lower Atlantic US | $ | Lower Atlantic No 2 Diesel Retail Average Prices (Dollars per Gallon) | Price
the average price of diesel in the central Atlantic US | $ | Central Atlantic No 2 Diesel Retail Average Prices (Dollars per Gallon) | Price
the USD/MXN exchange rate | MXN | USD/MXN exchange rate | Rate
the USD/JPY exchange rate | | USD/JPY exchange rate | Rate
the USD/CAD exchange rate | | USD/CAD exchange rate | Rate
the EUR/USD exchange rate | | EUR/USD exchange rate | Rate
Donald Trump's approval rating | % | Donald Trump approval rating | Approve
Donald Trump's net approval rating | % | Donald Trump net approval rating | Net
the Baker Hughes US oil rig count | | Baker Hughes US oil rig count | Rig count
the Baker Hughes US gas rig count | | Baker Hughes US gas rig count | Rig count
the Arctic sea ice extent | | Arctic sea ice extent | Extent
the Antarctic sea ice extent | | Antarctic sea ice extent | Extent
the water level of Lake Mead | feet | Lake Mead Water Level | Level
the water level of Lake Powell | feet | Lake Powell Water Level | Level
""".strip().splitlines()
MANY_MONTHS = """
the US unemployment rate | % | Unemployment Rate | Rate
the Black unemployment rate in the US | % | Unemployment Rate - Black or African American | Rate
the U-6 unemployment rate in the US | % | US U-6 Unemployment Rate | Rate
the insured unemployment rate in the US | % | US Insured Unemployment Rate | Rate
the long-term unemployment rate in the US | % | US Long-Term Unemployment Rate | Rate
the preliminary US unemployment rate | % | US Unemployment Rate (Preliminary) | Rate
the Texas unemployment rate | % | Unemployment Rate in Texas | Rate
the US labor force participation rate | % | Labor Force Participation Rate | Rate
the annual US CPI inflation rate | % | Consumer Price Index (CPI): annual inflation rate | Rate
the annual US core CPI inflation rate | % | Core CPI: annual inflation rate | Rate
the annual US PCE inflation rate | % | PCE Price Index: annual inflation rate | Rate
the annual UK CPI inflation rate | % | UK CPI annual inflation rate | Rate
Turkey's annual inflation rate | % | Turkey annual inflation rate | Rate
Turkey's monthly inflation rate | % | Turkey monthly inflation rate | Rate
the ISM Manufacturing PMI | | ISM Manufacturing PMI | Value
the ISM Services PMI | | ISM Services PMI | Value
US existing home sales | | Existing Home Sales | Value
US new home sales | | New One Family Houses Sold: New home sales | Value
the S&P Case-Shiller US National Home Price Index | | S&P Case-Shiller U.S. National Home Price Index | Value
the S&P Case-Shiller 20-City Home Price Index | | S&P Case-Shiller 20-City Composite Home Price Index | Value
""".strip().splitlines()
MANY_QUARTERS = """
US GDP | $ | US GDP | GDP
US GDP per capita | $ | US GDP Per Capita | GDP
""".strip().splitlines()


def cases(lines: list[str], when: str, dates: list) -> list[tuple]:
    found = []
    for n, line in enumerate(lines):
        asked, unit, page, name = (part.strip() for part in line.split("|"))
        title = f"What will be {asked} {when}"
        values = table(f"Date|{name}", dates, noise(len(dates), 50 + n))
        found.append((title, unit or None, page, values))
    return found


CASES = cases(MANY, DAY, WORKING)
CASES += cases(MANY_MONTHS, MONTH, [f"{day:%B %Y}" for day in months(30)])
# The last quarter of 2026 has not finished.
ENDED = [f"Q{q} {year}" for year in range(2026, 2020, -1) for q in (4, 3, 2, 1)][1:]
CASES += cases(MANY_QUARTERS, QUARTER, ENDED)


def takes(title: str, unit: str | None, page: str, values: Table) -> bool:
    source = Source("http://a.com/", page, (values,))
    return isinstance(find(question(title, unit=unit), [source], TODAY), Found)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case[2])
def test_only_its_own_page_answers_a_question(case):
    title, unit, *own = case
    assert takes(title, unit, *own)
    others = [other[2:] for other in CASES if other is not case]
    assert [page for page, values in others if takes(title, unit, page, values)] == []


def test_all_the_pages_at_the_same_time():
    """A question in a group can cite the pages of all the others."""
    sources = [Source("http://a.com/", page, (values,)) for *_, page, values in CASES]
    for title, unit, page, values in CASES:
        found = find(question(title, unit=unit), sources, TODAY)
        newest = float(values.rows[1][1])
        assert isinstance(found, Found) and found.series.values[-1] == newest, page
