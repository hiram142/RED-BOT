"""First look at the real sources of closed questions. It needs no key."""

import collections
import time
from pathlib import Path

from red_bot.quiet import hide_library_messages

hide_library_messages()

import forecasting_tools
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot import pages, research
from red_bot.web import Unread, Web

FILE = "agents_and_tools/question_generators/q3_q4_quarterly_questions.json"


def main() -> None:
    file = Path(forecasting_tools.__file__).parent / FILE
    web, count = Web(), collections.Counter()
    for question in DataOrganizer.load_questions_from_file_path(str(file)):
        kind = question.get_question_type()
        print(f"\n## {question.id_of_post} {kind}: {question.question_text[:90]}")
        for link in research.links(question):
            start = time.monotonic()
            try:
                page = web.read(link)
            except Unread as reason:
                count[str(reason)] += 1
                print(
                    f"  -- {link[:110]}\n     {reason}  {time.monotonic() - start:.1f}s"
                )
                continue
            document = pages.read(page)
            text = sum(len(b) for b in document.blocks if isinstance(b, str))
            count["read" if text > 500 or document.tables() else "almost empty"] += 1
            print(f"  ok {link[:110]}")
            print(
                f"     {page.kind} {len(page.text)} chars, text {text} in "
                f"{len(document.blocks)} blocks, {len(document.tables())} tables"
                f"  {time.monotonic() - start:.1f}s  {document.title[:70]!r}"
            )
            for table in document.tables()[:6]:
                names = [name[:18] for name in table.names()[:7]]
                first = [cell[:18] for cell in table.rows[table.header][:7]]
                last = [cell[:18] for cell in table.rows[-1][:7]]
                size = f"{len(table.rows)}x{len(table.rows[0])}"
                print(f"       {size} {table.title[:40]!r} {names} | {first} | {last}")
    print("\nPages:", dict(count))


if __name__ == "__main__":
    main()
