"""Trial: the text that the models would get, from public pages of governments."""

from datetime import UTC, datetime

from red_bot.quiet import hide_library_messages

hide_library_messages()

from forecasting_tools.data_models.questions import NumericQuestion

from red_bot import research
from red_bot.web import Web

ASKED = [
    ("What will the U.S. seasonally adjusted annual rate (SAAR) of total privately-owned housing starts be for December 2026, in thousands of units?",
     "This question resolves to the preliminary U.S. seasonally adjusted annual rate (SAAR) of total privately-owned housing starts for December 2026, expressed in thousands of units, as reported in the U.S. Census Bureau's \"New Residential Construction\" press release. The figure can be found at https://www.census.gov/construction/nrc/current/index.html (and the linked PDF) under \"Housing Starts\".", 800, 2200, "thousand units"),
    ("How many confirmed measles cases will the CDC report in the United States for 2026, as of the update closest to January 7, 2027?",
     "Resolves as the number of confirmed cases reported at [CDC](https://www.cdc.gov/measles/data-research/index.html).", 1000, 30000, "cases"),
    ("How many southwest land border encounters will be reported by US Customs and Border Protection for December 2026?",
     "According to the [CBP dashboard](https://www.cbp.gov/newsroom/stats/southwest-land-border-encounters).", 5000, 19000, "encounters"),
    ("What will be the average price of diesel in the lower Atlantic U.S. on December 28, 2026?",
     "According to the [EIA](https://www.eia.gov/petroleum/gasdiesel/), row \"Lower Atlantic (PADD1C)\", U.S. On-Highway Diesel Fuel Prices.", 4.5, 5.6, "$"),
    ("What will US airline passenger volume be on December 31, 2026, according to the TSA?",
     "TSA posts the data at the following link: https://www.tsa.gov/travel/passenger-volumes", 1000000, 4000000, "passengers"),
    ("What will the 10-year Treasury constant maturity yield be on January 4, 2027?",
     "According to the [H.15 release](https://www.federalreserve.gov/releases/h15/) of the Federal Reserve.", 4, 6, "%"),
    ("What annualized real GDP growth will the BEA report for Q4 2026?",
     "According to https://www.bea.gov/data/gdp/gross-domestic-product.", -2, 8, "%"),
    ("How many executive orders will Donald Trump sign in January 2027?",
     "According to [the White House](https://www.whitehouse.gov/presidential-actions/) and [Federal Register](https://www.federalregister.gov/presidential-documents/executive-orders).", 0, 40, "orders"),
    ("What will the CSI 300 index close at in 2026?",
     "See [Wikipedia](https://en.wikipedia.org/wiki/CSI_300_Index).", 3000, 6000, None),
    ("Will Anthropic or Mistral AI sign the European Commission's AI Pact before September 1, 2026?",
     "This question resolves as **Yes** if Anthropic or Mistral AI appear at the AI Pact [Signatories of the pledges](https://digital-strategy.ec.europa.eu/en/policies/ai-pact#ecl-inpage-Signatories-of-the-AI-Pact) list maintained by the European Commission.", 0, 1, None),
    ("How many barrels of oil will be in the US Strategic Petroleum Reserve on December 25, 2026?",
     "According to the [EIA](https://www.eia.gov/dnav/pet/pet_stoc_wstk_dcu_nus_w.htm).", 200000, 500000, "thousand barrels"),
    ("What will the world population be in 2027?",
     "See https://en.wikipedia.org/wiki/World_population", 8e9, 9e9, "people"),
]


def main() -> None:
    web, today = Web(), datetime.now(UTC).date()
    for title, rules, low, high, unit in ASKED:
        question = NumericQuestion(
            question_text=title, resolution_criteria=rules, lower_bound=low, upper_bound=high,
            open_lower_bound=True, open_upper_bound=True, unit_of_measure=unit, id_of_question=abs(hash(title)),
        )
        found = research.study(question, web, today)
        print(f"\n######## {title}\n{found.notes}\n{found.motor}\n{len(found.text.encode())} bytes\n{found.text}")


if __name__ == "__main__":
    main()
