"""What each run spent on a question, noted in a private comment on the question.

A run knows nothing about the ones before it. So the bot leaves two notes: before it
asks any model, one that keeps aside all the money left for the question, and at the
end, one with what it really cost. If a run is cut in the middle, only the first note
exists, and all of that money counts as spent.

A note has no forecast, reasoning or key, and it never takes the place of the comment
that explains a forecast. `runner.py` decides when to write and read them.
"""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

START = "RED-BOT spending "
MARK = START + "1: "  # 1 is the version of this format

# For the people who find a note when the site makes the bot's comments public.
MEANING = (
    "This is not a forecast. RED-BOT notes here what its AI models can cost on this "
    "question before it asks them, and what they cost at the end, so that all its runs "
    "together stay under one limit."
)


@dataclass(frozen=True)
class Spending:
    question: int  # one post can hold several questions
    run: str  # a name that the two notes of a run share
    dollars: float
    done: bool  # False: kept aside before asking. True: the real cost


def write(spending: Spending) -> str:
    return f"{MARK}{json.dumps(asdict(spending), allow_nan=False)}\n\n{MEANING}"


def is_note(comment: str) -> bool:
    """It only looks at the start, because a model's reasoning can quote anything."""
    return comment.startswith(START)


def by_run(comments: Iterable[str], question: int) -> dict[str, float]:
    """The dollars of each run that paid for a question, or that could have.

    A note that cannot be read is an error, so the bot never pays without knowing.
    """
    runs: dict[str, Spending] = {}
    for comment in comments:
        if not is_note(comment):
            continue
        found, _ = json.JSONDecoder().raw_decode(comment.removeprefix(MARK))
        note = Spending(**found)
        if note.question == question and (note.done or note.run not in runs):
            runs[note.run] = note
    return {run: note.dollars for run, note in runs.items()}
