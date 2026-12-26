"""One call to one model: its answer and what it cost, or why there is no answer.

Any provider with an OpenAI-style chat API works. Its address, prices and the name of
its key are in models.toml. The library's own client is not used here, because it does
not say when an answer was cut, and it pays again when an answer comes back empty.

Problems are fixed phrases without the model's words, because run logs are public.
"""

import json
import os
import threading
import time
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3 import Retry

from red_bot.rules import MOST_TOKENS

FILE = Path(__file__).parent.parent / "models.toml"
PATIENCE = 600  # seconds for one model, with all its tries
PAUSES = (5, 20, 60, 120)  # seconds before each new try

# Errors that may pass on their own. Any other would only fail again.
PASSING = frozenset({408, 429, 500, 502, 503, 504, 529})

NO_MONEY = "it could go over the cost limit"
NO_CONNECTION = "the connection failed"
REFUSED = "the provider refused with error {status}"
UNREADABLE = "the provider sent something else"
BROKEN = "the provider failed halfway"
CUT = "the answer was cut"
FILTERED = "the provider filtered the answer"
UNFINISHED = "the answer did not end normally"
EMPTY = "the answer is empty"


@dataclass(frozen=True)
class Model:
    name: str  # short, for logs, comments and records
    model: str  # what its provider calls it
    url: str
    key: str  # the environment variable that holds the key, never the key
    input: float  # the most it can cost, in dollars per million tokens
    output: float
    options: Mapping[str, Any] = field(default_factory=dict)  # sent as they are
    tokens: int = MOST_TOKENS  # the most that it can write in one answer
    fee: float = 0.0  # dollars for the tools of one call, on top of its tokens

    def reading(self, prompt: str | int) -> float:
        """The most that reading can cost: a text, or a number of tokens."""
        tokens = bytes_of(prompt) if isinstance(prompt, str) else prompt
        return tokens * self.input / 1e6

    def most(self, prompt: str | int) -> float:
        """The most that one call can cost."""
        return self.reading(prompt) + self.tokens * self.output / 1e6 + self.fee


def bytes_of(text: str) -> int:
    """No text has more tokens than bytes, so this is the most that a model can count."""
    return len(text.encode())


def load(file: Path = FILE) -> list[Model]:
    """The models that forecast."""
    with open(file, "rb") as opened:
        return [Model(**entry) for entry in tomllib.load(opened)["models"]]


def load_guide(file: Path = FILE) -> Model | None:
    """The model that chooses what to look for in the news, if the file has one."""
    return _load_one(file, "guide")


def load_search(file: Path = FILE) -> Model | None:
    """The model that makes the searches of the web, if the file has one."""
    return _load_one(file, "search")


def _load_one(file: Path, name: str) -> Model | None:
    with open(file, "rb") as opened:
        entry = tomllib.load(opened).get(name)
    return Model(**entry) if entry else None


class Budget:
    """The money for one question. A call keeps its worst case aside before it starts,
    so calls that run at the same time cannot go over the limit together."""

    def __init__(self, dollars: float):
        self.left = dollars
        self._lock = threading.Lock()

    def take(self, dollars: float) -> bool:
        with self._lock:
            if dollars > self.left:
                return False
            self.left -= dollars
            return True

    def give_back(self, dollars: float) -> None:
        with self._lock:
            self.left += dollars


@dataclass(frozen=True)
class Reply:
    text: str = ""
    problem: str | None = None  # why there is nothing to use
    tokens: int = 0  # that the model wrote, with its reasoning
    cost: float = 0.0  # in dollars; the most it can be if the provider does not say
    read: int = 0  # tokens of the prompt, if the provider says it
    links: tuple[Any, ...] = ()  # what a search tool found, as the provider sends it


def note(model: Model, reply: Reply) -> str:
    """A line for the run's log, which is public."""
    said = reply.problem or "used"
    return f"{model.name}: {said}, {reply.tokens} tokens, {reply.cost:.4f} dollars"


def ask(
    model: Model,
    prompt: str,
    budget: Budget,
    patience: float | None = None,
    size: int | None = None,
) -> Reply:
    """One answer from one model. Only an error that may pass gets another try.

    `size` is the most tokens that the model can read, if the bot knows better than the
    bytes of the prompt.
    """
    deadline = time.monotonic() + (patience or PATIENCE)
    size = bytes_of(prompt) if size is None else size
    most = model.most(size)
    reply, wait, cost = Reply(problem=NO_MONEY), 0.0, 0.0
    for pause in (0, *PAUSES):
        pause = max(pause, wait)
        if time.monotonic() + pause > deadline or not budget.take(most):
            break
        time.sleep(pause)
        reply, wait = _call(model, prompt, size, deadline)
        budget.give_back(most - reply.cost)
        cost += reply.cost
        if wait is None:
            break
    return replace(reply, cost=cost)


def _call(
    model: Model, prompt: str, size: int, deadline: float
) -> tuple[Reply, float | None]:
    """The reply, and how long to wait before another try. None: do not try again."""
    try:
        status, wait, body = _send(model, prompt, deadline)
    except requests.RequestException:  # the model may have written all its answer
        return Reply(problem=NO_CONNECTION, cost=model.most(size)), 0.0
    if status != 200:
        # It comes before the model writes anything, but a tool can fail after it did.
        most = model.most(size) if model.fee else model.reading(size)
        cost = most if status >= 500 else 0.0
        reply = Reply(problem=REFUSED.format(status=status), cost=cost)
        return reply, wait if status in PASSING else None
    return _read(model, size, body)


def _send(model: Model, prompt: str, deadline: float) -> tuple[int, float, bytes]:
    """The status, the seconds that the provider asks to wait, and the body."""
    body = {
        "model": model.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": model.tokens,
        **model.options,
    }
    session = requests.Session()
    # A connection that never started costs nothing, so it is safe to try it again.
    never_started = Retry(connect=2, read=False, status=0, other=0, backoff_factor=2)
    session.mount(model.url, HTTPAdapter(max_retries=never_started))
    with (
        session,
        session.post(
            f"{model.url}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {os.environ[model.key].strip()}"},
            timeout=(10, max(1, deadline - time.monotonic())),
            allow_redirects=False,  # the key goes to this address only
            stream=True,
        ) as response,
    ):
        # Some providers send blanks while the model works, and those blanks would keep
        # the connection open forever. So the clock is checked at every byte.
        received = bytearray()
        for piece in response.iter_content(1):
            received += piece
            if time.monotonic() > deadline:
                raise requests.Timeout
        wait = seconds(response.headers.get("Retry-After"))
        return response.status_code, wait, bytes(received)


def _read(model: Model, size: int, raw: bytes) -> tuple[Reply, float | None]:
    try:
        body = json.loads(raw)
        spent = _spent(model, size, body.get("usage") or {})
        if not body.get("choices"):  # an error that came after the status
            code = body["error"].get("code")
            return replace(spent, problem=BROKEN), 0.0 if code in PASSING else None
        choice = body["choices"][0]
        finish = "error" if choice.get("error") else choice.get("finish_reason")
        text = choice["message"].get("content") or ""
        blank = not text.strip()
        links = choice["message"].get("annotations")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return Reply(problem=UNREADABLE, cost=model.most(size)), None
    if isinstance(links, list):
        spent = replace(spent, links=tuple(links))
    if finish == "error":
        return replace(spent, problem=BROKEN), 0.0
    if finish != "stop":
        problem = {"length": CUT, "content_filter": FILTERED}.get(finish, UNFINISHED)
        return replace(spent, problem=problem), None
    if blank:
        return replace(spent, problem=EMPTY), None
    return replace(spent, text=text), None


def _spent(model: Model, size: int, usage: Mapping[str, Any]) -> Reply:
    """A reply with nothing but its tokens and its cost."""
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        return Reply(cost=model.most(size))
    read = usage["prompt_tokens"]
    # Some providers leave the reasoning out of the second number, but not out of the total.
    total = usage.get("total_tokens") or 0
    written = max(usage["completion_tokens"], total - read)
    cost = usage.get("cost")
    priced = (read * model.input + written * model.output) / 1e6 + model.fee
    # Tools are new at OpenRouter. If its cost left out their fee, ours would still count.
    if cost is None or model.fee:
        cost = max(priced, cost or 0)
    return Reply(tokens=written, cost=float(cost), read=read)


def seconds(header: str | None) -> float:
    """How long a Retry-After header asks to wait."""
    try:
        return max(0.0, float(header or 0))
    except ValueError:  # the header can also be a date
        return 0.0
