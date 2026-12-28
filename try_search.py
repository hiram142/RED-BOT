"""Makes one search on the real OpenRouter, to see if the bot understands its results.

It needs the key in OPENROUTER_API_KEY and costs less than two cents. No model forecasts,
and it only prints how many results came, never what they say.
"""

import os
import sys

from red_bot.quiet import hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from red_bot.models import Budget, Model, load_search
from red_bot.websearch import WebSearch, tell

TOPIC = "Federal Reserve interest rate decision"  # there are always pages about it


def main(helper: Model | None = None) -> int:
    helper = helper or load_search()
    if not os.environ.get(helper.key, "").strip():
        print(f"{helper.key} is not set. Nothing was done.")
        return 2
    web = WebSearch(helper)
    look = web.search(TOPIC, Budget(web.most))
    size = len(tell([look]).encode())
    result = look.problem or f"{len(look.results)} results, {size:,} bytes"
    mark = "ok  " if look.results else "FAIL"
    print(f"{mark}  one search: {result}, {look.cost:.4f} dollars at most")
    return 0 if look.results else 1


if __name__ == "__main__":
    sys.exit(main())
