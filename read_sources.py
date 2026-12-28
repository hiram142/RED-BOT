"""Opens the real sources of 82 closed questions. It has no keys and asks no AI model.

It says how many pages the bot can read from this computer, because some sites do not
answer to the ones of GitHub. The questions closed in 2024 and 2025, and they come with
the forecasting-tools library.
"""

import os
import sys
from collections import Counter
from pathlib import Path

from red_bot.quiet import hide_library_messages

hide_library_messages()

import forecasting_tools
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.questions import MetaculusQuestion

from red_bot.research import study
from red_bot.web import Web

FILE = "agents_and_tools/question_generators/q3_q4_quarterly_questions.json"


def closed_questions() -> list[MetaculusQuestion]:
    file = Path(forecasting_tools.__file__).parent / FILE
    return DataOrganizer.load_questions_from_file_path(str(file))


def main() -> int:
    web = Web()
    pages, texts = Counter(), 0
    questions = closed_questions()
    for question in questions:
        # As if the bot had answered it when it opened.
        found = study(question, web, question.open_time.date())
        texts += bool(found.text)
        print(f"\n{question.id_of_post}  {question.question_text[:100]}")
        for address, result in found.pages:
            pages[result] += 1
            print(f"    {address[:100]}\n        {result}")
    lines = [
        "## Sources of closed questions",
        f"Pages: {sum(pages.values())}, cited by {len(questions)} questions",
        *(f"- {count}: {result}" for result, count in pages.most_common()),
        f"Questions with a text for the models: {texts} of {len(questions)}",
    ]
    summary = "\n\n".join(lines).replace("\n\n- ", "\n- ")
    print(f"\n{summary}")
    if file := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(file).write_text(summary + "\n")
    return 0 if texts else 1


if __name__ == "__main__":
    sys.exit(main())
