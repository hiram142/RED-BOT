"""Trial: which typical sources of tournament questions can the bot read?"""

import collections
import time

from red_bot import pages
from red_bot.web import Unread, Web

LINKS = """
https://finance.yahoo.com/quote/NVDA/
https://finance.yahoo.com/quote/BTC-USD/history/
https://finance.yahoo.com/quote/%5EGSPC/history/
https://fred.stlouisfed.org/series/DGS10
https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10
https://fred.stlouisfed.org/data/DGS10
https://www.bls.gov/charts/consumer-price-index/consumer-price-index-average-price-data.htm
https://data.bls.gov/timeseries/APU0000708111
https://www.google.com/finance/quote/NVDA:NASDAQ
https://www.nasdaq.com/market-activity/stocks/nvda/historical
https://stooq.com/q/d/?s=nvda.us
https://www.investing.com/indices/us-spx-500-historical-data
https://tradingeconomics.com/united-states/inflation-cpi
https://www.multpl.com/s-p-500-pe-ratio/table/by-month
https://www.currentmarketvaluation.com/models/buffett-indicator.php
https://gs.statcounter.com/search-engine-market-share
https://www.eia.gov/dnav/pet/hist/RWTCD.htm
https://www.eia.gov/petroleum/gasdiesel/
https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_daily_mlo.csv
https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt
https://subredditstats.com/r/environment
https://www.cbp.gov/newsroom/stats/southwest-land-border-encounters
https://www.zambezira.org/hydrology/lake-levels
https://agsi.gie.eu/
https://ourworldindata.org/grapher/life-expectancy.csv
https://www.cdc.gov/measles/data-research/index.html
https://data.unhcr.org/en/situations/syria/location/113
https://www.federalreserve.gov/releases/h15/
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value=2026
https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv
https://www.coingecko.com/en/coins/bitcoin/historical_data
https://www.macrotrends.net/2577/sp-500-pe-ratio-price-to-earnings-chart
https://www.marketwatch.com/investing/stock/nvda
https://steamdb.info/app/2246340/charts/
https://steamcharts.com/app/2246340
https://www.the-numbers.com/box-office-chart/daily
https://www.realclearpolling.com/polls/approval/donald-trump/approval-rating
https://www.natesilver.net/p/trump-approval-ratings-nate-silver-bulletin
https://www.bea.gov/data/gdp/gross-domestic-product
https://www.census.gov/construction/nrc/current/index.html
https://www.freddiemac.com/pmms
https://www.zillow.com/research/data/
https://www.worldometers.info/world-population/
https://ncses.nsf.gov/
https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html
https://www.x-rates.com/average/?from=USD&to=MXN&amount=1&year=2026
https://www.billboard.com/charts/hot-100/
https://www.cmegroup.com/markets/interest-rates/cme-fedwatch-tool.html
https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_month.csv
https://www.spaceweatherlive.com/en/solar-activity/solar-cycle.html
https://api.github.com/repos/python/cpython
"""


def main() -> None:
    web, count = Web(), collections.Counter()
    for link in LINKS.split():
        start = time.monotonic()
        try:
            page = web.read(link)
        except Unread as reason:
            count[str(reason)] += 1
            print(f"\n-- {link[:120]}\n   {reason}  {time.monotonic() - start:.1f}s")
            continue
        document = pages.read(page)
        text = sum(len(b) for b in document.blocks if isinstance(b, str))
        count["read" if text > 500 or document.tables() else "almost empty"] += 1
        print(f"\nok {link[:120]}  {time.monotonic() - start:.1f}s")
        print(
            f"   {page.kind} {len(page.text)} chars, text {text} in "
            f"{len(document.blocks)} blocks, {len(document.tables())} tables  "
            f"{document.title[:80]!r}"
        )
        big = sorted(document.tables(), key=lambda t: -len(t.rows))[:4]
        for table in big:
            names = [name[:24] for name in table.names()[:9]]
            first = [cell[:16] for cell in table.rows[table.header][:9]]
            last = [cell[:16] for cell in table.rows[-1][:9]]
            size = f"{len(table.rows)}x{len(table.rows[0])}"
            print(
                f"     {size} {table.title[:50]!r}\n       {names}\n       {first}\n       {last}"
            )
    print("\nPages:", dict(count))


if __name__ == "__main__":
    main()
