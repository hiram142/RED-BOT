"""Makes the two searches of news on the real AskNews, to see if the bot understands it.

It needs the key in ASKNEWS_API_KEY and spends six credits. It asks no AI model, and it
only prints how many articles came, never what they say.
"""

import os
import sys

from red_bot.quiet import hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from red_bot.asknews import ARCHIVE, KEY, RECENT, URL, AskNews, NoNews

TOPIC = "Federal Reserve interest rate decision"  # there is always news about it


def main(url: str = URL) -> int:
    key = os.environ.get(KEY, "").strip()
    if not key:
        print(f"{KEY} is not set. Nothing was done.")
        return 2
    service, failed = AskNews(key, url), False
    for hours in (RECENT, ARCHIVE):
        before = service.credits
        try:
            found = service.search(TOPIC, hours)
            days = sorted(article.day for article in found)
            result = f"{len(found)} articles, {service.credits - before} credits"
            result += f", from {days[0]} to {days[-1]}" if found else ""
        except NoNews as reason:
            found, result = [], str(reason)
        failed |= not found
        print(f"{'FAIL' if not found else 'ok  '}  last {hours} hours: {result}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
