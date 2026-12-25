"""Compares the season's forecasts with the motor and without it. See ANALYSIS_PLAN.md.

    uv run python analyze.py season.json --table questions.csv > report.md

The file has the posts of the tournament as the Metaculus API returns them, each with
the bot's comments, and the moment when they were downloaded:

    {"tournament": "spring-futureeval-2027", "downloaded": "2027-06-20T18:00:00Z",
     "posts": [{"id": 1, "question": {...}, "projects": {...}, "comments": [...]}]}
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from red_bot.analysis import Season, TooEarly, Unexplained, report, sort_out

COLUMNS = ("post", "series", "kind", "steps", "failed_models")
COLUMNS += ("without_motor", "with_motor", "d")


def save_table(season: Season, path: Path) -> None:
    """One row per question, so that anyone can repeat the comparison."""
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.writer(file)
        table.writerow(COLUMNS)
        for question in season.compared:
            table.writerow(getattr(question, column) for column in COLUMNS)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--table", type=Path, help="also save the numbers by question")
    options = parser.parse_args(arguments)
    try:
        season = sort_out(json.loads(options.file.read_text(encoding="utf-8")))
    except (TooEarly, Unexplained) as stop:
        print(stop, "Nothing was compared.", file=sys.stderr)
        return 1
    if options.table:
        save_table(season, options.table)
    print(report(season), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
