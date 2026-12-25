"""Run logs are public, so they never show forecasts, reasoning or keys.

The library writes forecasts and server replies to its own logs and errors.
Here its messages are counted but not shown, and errors are reduced to their
type and HTTP status. RED-BOT's own warnings are written to be public, so they are
shown whole.
"""

import logging
import re
from collections import Counter


class Hidden(logging.Handler):
    """Counts warnings from other packages without showing their text."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.count: Counter[str] = Counter()
        self.unreadable: list[str] = []
        self.own: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith("red_bot."):
            self.own.append(record.getMessage())
            return
        # The library drops a question that it cannot read and only says so here.
        lost = re.match(r"Error processing post ID (\d+: \w+)", record.getMessage())
        if lost:
            self.unreadable.append(lost[1])  # post number and type of error
        else:
            self.count[f"{record.levelname.lower()} in {record.name}"] += 1


def hide_library_messages() -> Hidden:
    """Replaces every log handler, including the ones that packages add for themselves."""
    logging.captureWarnings(True)  # otherwise they go straight to the screen
    hidden = Hidden()
    logging.getLogger().handlers = [hidden]
    for name in list(logging.root.manager.loggerDict):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = True
    return hidden


def describe(error: BaseException) -> str:
    """An error as text that is safe to publish."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return type(error).__name__ + (f" {status}" if status else "")
