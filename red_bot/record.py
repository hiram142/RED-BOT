"""The record of a forecast: one line at the end of the bot's comment on a question.

It has the numbers that rebuild the two forecasts of the season's experiment, with
the motor and without it. The bot makes its forecast from the record, so the two
cannot differ. The analysis of the season reads only these lines.
"""

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from forecasting_tools.data_models.questions import NumericQuestion

from red_bot.curves import smooth_curve
from red_bot.motor import Kind, Pair, Predictive, Rejection, motor_curve, pair

MARK = "RED-BOT record 1: "  # 1 is the version of this format


@dataclass(frozen=True)
class Record:
    code: str  # short commit of the code that made the forecast
    # Center and scale of the smooth curve of each model. None if the model failed.
    models: dict[str, tuple[float, float] | None]
    motor: Predictive | Rejection | None = None  # None if the bot found no series
    series: str | None = None  # the name that `series_name` gives to it
    kind: Kind | None = None

    def rebuild(self, question: NumericQuestion) -> Pair:
        """The two forecasts, exactly as the bot made them."""
        curves = [smooth_curve(question, *fit) for fit in self.models.values() if fit]
        used = isinstance(self.motor, Predictive)
        return pair(curves, motor_curve(self.motor, question) if used else None)


def code_version() -> str:
    """The commit that is running. GitHub says it; on a computer, git knows it."""
    if commit := os.environ.get("GITHUB_SHA"):
        return commit[:7]
    command = ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"]
    try:
        found = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):  # no git, or a loose copy
        return "unknown"
    return found.stdout[:7]


def series_name(source: str, unit: str) -> str:
    """One name per public series, so that questions about the same one go together.

    Capital letters, spaces and the start of a web address make no difference.
    """

    def plain(text: str) -> str:
        text = " ".join(text.lower().split())
        return re.sub(r"^https?://(www\.)?", "", text).rstrip("/.")

    return f"{plain(source)} | {plain(unit)}"


def write(record: Record) -> str:
    return MARK + json.dumps(asdict(record), allow_nan=False)


def read(text: str) -> Record | None:
    """The record in a comment, or None if it has no complete one.

    The last one counts, because the bot writes it after the models' reasoning, and
    that text can quote anything.
    """
    start = text.rfind(MARK)
    if start < 0:
        return None
    try:
        found, _ = json.JSONDecoder().raw_decode(text, start + len(MARK))
        motor, kind = found["motor"], found["kind"]
        if motor is not None:
            motor = Rejection(**motor) if "rule" in motor else Predictive(**motor)
        return Record(
            code=found["code"],
            models={
                name: None if fit is None else (float(fit[0]), float(fit[1]))
                for name, fit in found["models"].items()
            },
            motor=motor,
            series=found["series"],
            kind=None if kind is None else Kind(kind),
        )
    except (ValueError, KeyError, TypeError, AttributeError, IndexError):
        return None
