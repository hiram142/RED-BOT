"""Trial: do the official data addresses of governments answer to GitHub's machines?"""

from red_bot import pages
from red_bot.web import Unread, Web

PLACES = """
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/2026/all?type=daily_treasury_yield_curve&field_tdr_date_value=2026&page&_format=csv
https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value_month=202612
https://api.bls.gov/publicAPI/v1/timeseries/data/LNS14000000
https://api.bls.gov/publicAPI/v2/timeseries/data/CUSR0000SA0?latest=true
https://www.bls.gov/news.release/empsit.nr0.htm
https://www.bls.gov/news.release/cpi.nr0.htm
https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=EMD_EPD2D_PTE_R1Z_DPG&f=W
https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=EMM_EPMR_PTE_NUS_DPG&f=W
https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=WCSSTUS1&f=W
https://www.eia.gov/dnav/pet/hist/RBRTED.htm
https://www.eia.gov/dnav/pet/hist/RBRTEM.htm
https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series=bf17364827e38702b42a58cf8eaa3f78&lastobs=100&from=&to=&filetype=csv&label=include&layout=seriescolumn
https://data-api.ecb.europa.eu/service/data/EXR/D.USD.EUR.SP00.A?lastNObservations=60&format=csvdata
https://www.freddiemac.com/pmms/docs/PMMS_history.csv
https://www.census.gov/econ/currentdata/dbsearch?programCode=RESCONST&startYear=2024&endYear=2026&categories[]=ASTARTS&dataType=TOTAL&geoLevel=US&adjusted=1&notAdjusted=0&errorData=0
https://www.cbp.gov/document/stats/nationwide-encounters
https://www.abs.gov.au/statistics/labour/employment-and-unemployment/labour-force-australia/latest-release
https://www.ssb.no/en
""".split()


def main() -> None:
    web = Web()
    for place in PLACES:
        try:
            page = web.read(place)
        except Unread as reason:
            print("\n--", place[:150], "|", reason)
            continue
        document = pages.read(page)
        text = sum(len(b) for b in document.blocks if isinstance(b, str))
        print("\nok", place[:150], "|", page.kind, len(page.text), "text", text, repr(document.title[:80]))
        for table in sorted(document.tables(), key=lambda t: -len(t.rows))[:3]:
            print("    ", len(table.rows), "x", len(table.rows[0]), [n[:18] for n in table.names()[:9]])
            print("         ", [c[:14] for c in table.rows[table.header][:12]])
            print("         ", [c[:14] for c in table.rows[-1][:12]])


if __name__ == "__main__":
    main()
