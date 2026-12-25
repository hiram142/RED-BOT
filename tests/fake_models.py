"""A local stand-in for a provider of AI models, so tests never pay for an answer.

Fields, statuses and errors follow OpenRouter's documentation (December 2026), which
uses the OpenAI chat format.
"""

import json
import threading
from collections import defaultdict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

KEY = "key-that-must-stay-private"
THOUGHTS = "Some private reasoning."

Reply = Callable[[BaseHTTPRequestHandler, dict], None]


def follow(prompt: str) -> str:
    """What a model that follows the instructions says: it fills in the last line."""
    line = prompt.strip().splitlines()[-1]
    blanks = line.count("...")
    numbers = [1 / (blanks or 1)] * blanks
    if '"Yes"' in line:
        numbers = [0.7]
    elif '"10%"' in line:
        numbers = [30, 36, 46, 54, 64, 70]
    for number in numbers:
        line = line.replace("...", str(number), 1)
    return f"{THOUGHTS}\n\n{line}"


def says(
    text: str | None = None,
    finish: str | None = "stop",
    usage: dict | None = None,
    error: dict | None = None,
) -> Reply:
    """An answer. Without a text, the model does what the prompt asks."""

    def reply(handler, asked: dict) -> None:
        said = follow(asked["messages"][0]["content"]) if text is None else text
        message = {"role": "assistant", "content": said, "refusal": None}
        choice = {"index": 0, "finish_reason": finish, "message": message}
        if error:
            choice["error"] = error
        spent = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
        body = {"id": "gen-1", "object": "chat.completion", "created": 1798171200}
        body |= {"model": asked["model"], "choices": [choice]}
        body["usage"] = {**spent, "cost": 0.01} if usage is None else usage
        answer(handler, 200, body)

    return reply


def sends(body, status: int = 200, **headers: str) -> Reply:
    return lambda handler, _: answer(handler, status, body, headers)


def refuses(status: int, **headers: str) -> Reply:
    return sends(
        {"error": {"code": status, "message": "private text"}}, status, **headers
    )


def hangs_up(handler, _) -> None:
    """The connection ends before any answer."""
    handler.close_connection = True


def never_starts(handler, _) -> None:
    """The connection stays open, and nothing comes."""
    handler.server.closing.wait(30)


def never_ends(handler, _) -> None:
    """Some providers send blanks while the model works. This one does not stop."""
    handler.send_response(200)
    handler.end_headers()
    try:
        while not handler.server.closing.wait(0.01):
            handler.wfile.write(b" ")
    except OSError:  # the bot left
        pass


def answer(handler, status: int, body, headers: dict | None = None) -> None:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    handler.send_response(status)
    for name, value in (headers or {}).items():
        handler.send_header(name.replace("_", "-"), value)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class FakeModels:
    def __init__(self):
        self.next: dict[str, list[Reply]] = defaultdict(list)  # by model, in order
        self.asked: list[dict] = []  # the body of every call that arrived
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.closing = threading.Event()
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/v1"
        threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def calls(self) -> list[str]:
        return [body["model"] for body in self.asked]

    def close(self) -> None:
        self.server.closing.set()
        self.server.shutdown()
        self.server.server_close()


def _handler(provider: FakeModels) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            provider.asked.append(asked)
            if self.path != "/api/v1/chat/completions":
                return refuses(404)(self, asked)
            if self.headers.get("Authorization") != f"Bearer {KEY}":
                return refuses(401)(self, asked)
            waiting = provider.next[asked["model"]]
            return (waiting.pop(0) if waiting else says())(self, asked)

        def log_message(self, *_):
            pass

    return Handler
