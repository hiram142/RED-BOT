"""Runs RED-BOT. Phase 1: fixed forecasts, in the bot testing area only."""

import argparse
import os
import sys

from red_bot.quiet import describe, hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from red_bot.rules import QUESTION_TYPES
from red_bot.runner import Result, run
from red_bot.site import API_URL, Site


def read_options(arguments: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="send the forecasts; without this, nothing is sent",
    )
    parser.add_argument(
        "--per-type", type=int, default=1, metavar="N", help="questions of each type"
    )
    parser.add_argument(
        "--repeat", action="store_true", help="forecast again what is already done"
    )
    return parser.parse_args(arguments)


def passed(kind: str, results: list[Result]) -> bool:
    of_this_kind = [result.ok for result in results if result.type == kind]
    return bool(of_this_kind) and all(of_this_kind)


def main(
    arguments: list[str] | None = None, base_url: str = API_URL, pause: float = 3.5
) -> int:
    options = read_options(arguments)
    token = os.environ.get("METACULUS_TOKEN", "").strip()
    if not token:
        print("METACULUS_TOKEN is not set. Nothing was done.")
        return 2

    hidden = hide_library_messages()
    print("RED-BOT phase 1: fixed forecasts, bot testing area only")
    print("Mode:", "publish" if options.publish else "dry run, nothing is sent")
    site = Site(token, base_url, pause)
    try:
        if site.account().get("is_bot") is False:
            print("This token belongs to a person. Use the bot's token.")
            return 2
        seen, results = run(site, options.publish, options.per_type, options.repeat)
    except Exception as error:
        print("Could not read from Metaculus:", describe(error))
        return 1

    counts = ", ".join(f"{n} {kind}" for kind, n in sorted(seen.items()))
    print("Open questions:", counts or "none")
    for result in results:
        mark = "ok  " if result.ok else "FAIL"
        print(f"  {mark}  {result.type:15}  post {result.post_id}  {result.detail}")
    for note in hidden.own:
        print(f"  note  {note}")
    for post in hidden.unreadable:
        print(f"  note  could not read post {post}")
    for source, n in sorted(hidden.count.items()):
        print(f"  note  {n} hidden {source}")

    done = sum(passed(kind, results) for kind in QUESTION_TYPES)
    verb = "published" if options.publish else "ready"
    print(f"Question types {verb}: {done} of {len(QUESTION_TYPES)}")
    return 0 if done == len(QUESTION_TYPES) else 1


if __name__ == "__main__":
    sys.exit(main())
