"""Runs RED-BOT in the bot testing area, with fixed forecasts or with AI models."""

import argparse
import os
import sys
from functools import partial
from pathlib import Path

from red_bot.quiet import describe, hide_library_messages

hide_library_messages()  # first, because the library also logs while it loads

from red_bot import ensemble, models, news, research, steps
from red_bot.asknews import KEY, URL, AskNews
from red_bot.rules import QUESTION_TYPES
from red_bot.runner import Result, fixed, run
from red_bot.site import API_URL, Site
from red_bot.web import Web
from red_bot.websearch import WebSearch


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
    parser.add_argument(
        "--models",
        type=Path,
        nargs="?",
        const=models.FILE,
        metavar="FILE",
        help="ask the AI models in this file (models.toml if you give none), which "
        "costs money; without this, forecasts are fixed placeholders",
    )
    return parser.parse_args(arguments)


def passed(kind: str, results: list[Result]) -> bool:
    of_this_kind = [result.ok for result in results if result.type == kind]
    return bool(of_this_kind) and all(of_this_kind)


def main(
    arguments: list[str] | None = None,
    base_url: str = API_URL,
    pause: float = 3.5,
    news_url: str = URL,
) -> int:
    options = read_options(arguments)
    token = os.environ.get("METACULUS_TOKEN", "").strip()
    if not token:
        print("METACULUS_TOKEN is not set. Nothing was done.")
        return 2

    make, least, source = fixed, None, "fixed forecasts"
    if options.models:
        chosen = models.load(options.models)
        guide = models.load_guide(options.models)
        helper = models.load_search(options.models)
        keys = {model.key for model in [*chosen, guide, helper] if model}
        if missing := sorted(k for k in keys if not os.environ.get(k, "").strip()):
            print(f"{', '.join(missing)} is not set. Nothing was done.")
            return 2
        study = research.reader(Web())
        web = WebSearch(helper) if helper else None
        search = ensemble.no_news
        if key := os.environ.get(KEY, "").strip():
            search = partial(news.look, service=AskNews(key, news_url), guide=guide)
        make = partial(
            ensemble.forecast, models=chosen, study=study, search=search, web=web
        )
        least = partial(ensemble.least, models=chosen, study=study)
        source = f"forecasts from {len(chosen)} AI models"

    hidden = hide_library_messages()
    print(f"RED-BOT: {source}, bot testing area only")
    print("Mode:", "publish" if options.publish else "dry run, nothing is sent")
    if options.models:
        print("News:", "AskNews" if key else f"none, because {KEY} is not set")
        most = f"at most {steps.MOST_STEPS} searches of each model on each question"
        print("Web:", most if web else "no searches")
    site = Site(token, base_url, pause)
    try:
        if site.account().get("is_bot") is False:
            print("This token belongs to a person. Use the bot's token.")
            return 2
        seen, results = run(
            site, options.publish, options.per_type, options.repeat, make, least
        )
    except Exception as error:
        print("Could not read from Metaculus:", describe(error))
        return 1

    counts = ", ".join(f"{n} {kind}" for kind, n in sorted(seen.items()))
    print("Open questions:", counts or "none")
    for result in results:
        mark = "ok  " if result.ok else "FAIL"
        print(f"  {mark}  {result.type:15}  post {result.post_id}  {result.detail}")
        for note in result.notes:
            print(f"        {note}")
    for note in hidden.own:
        print(f"  note  {note}")
    for post in hidden.unreadable:
        print(f"  note  could not read post {post}")
    for source, n in sorted(hidden.count.items()):
        print(f"  note  {n} hidden {source}")

    if options.models:
        spent = sum(result.cost for result in results)
        print(f"Spent on models: {spent:.4f} dollars at most")
    done = sum(passed(kind, results) for kind in QUESTION_TYPES)
    verb = "published" if options.publish else "ready"
    print(f"Question types {verb}: {done} of {len(QUESTION_TYPES)}")
    return 0 if done == len(QUESTION_TYPES) else 1


if __name__ == "__main__":
    sys.exit(main())
