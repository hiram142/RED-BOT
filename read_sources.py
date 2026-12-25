"""Opens the real sources of 82 closed questions. It has no keys and asks no AI model.

It says how many pages the bot can read from this computer, because some sites do not
answer to the ones of GitHub, and in how many questions it finds a series of past values.
The questions closed in 2024 and 2025, and they come with the forecasting-tools library.
"""

import os
import sys
from collections import Counter
from pathlib import Path

from red_bot.quiet import hide_library_messages

hide_library_messages()

import forecasting_tools
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.questions import MetaculusQuestion, NumericQuestion

from red_bot.research import MOST_PAGES, Study, links, study
from red_bot.web import Unread, Web

FILE = "agents_and_tools/question_generators/q3_q4_quarterly_questions.json"
WARNING = (
    "This does not replace the goal of phase 2: the right series in at least 21 of 30 "
    "closed questions of the tournament for bots. Nobody has checked these series."
)


def closed_questions() -> list[MetaculusQuestion]:
    file = Path(forecasting_tools.__file__).parent / FILE
    return DataOrganizer.load_questions_from_file_path(str(file))


def main(web: Web | None = None) -> int:
    web = web or Web()
    pages, texts, series = Counter(), 0, Counter()
    questions = closed_questions()
    for question in questions:
        # The series ends when the question opened, as if the bot had answered it then.
        found = study(question, web, question.open_time.date())
        texts += bool(found.text)
        print(f"\n{question.id_of_post}  {question.question_text[:100]}")
        for link in links(question)[:MOST_PAGES]:
            result = _result(web, link)
            pages[result] += 1
            print(f"    {link[:100]}\n        {result}")
        if isinstance(question, NumericQuestion):
            series[found.notes[-1]] += 1
        for note in found.notes[1:]:
            print(f"    {note}")
    lines = [
        "## Sources of closed questions",
        f"Pages: {sum(pages.values())}, cited by {len(questions)} questions",
        *(f"- {count}: {result}" for result, count in pages.most_common()),
        f"Questions with a text for the models: {texts} of {len(questions)}",
        f"Questions about a number: {sum(series.values())}",
        *(f"- {count}: {result}" for result, count in series.most_common()),
        WARNING,
    ]
    summary = "\n\n".join(lines).replace("\n\n- ", "\n- ")
    print(f"\n{summary}")
    if file := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(file).write_text(summary + "\n")
    return 0 if texts else 1


def _result(web: Web, link: str) -> str:
    """What happened with a page. The bot already asked for it, so it does not ask again."""
    try:
        web.read(link)
    except Unread as reason:
        return str(reason)
    return "read"


if __name__ == "__main__":
    sys.exit(main())
