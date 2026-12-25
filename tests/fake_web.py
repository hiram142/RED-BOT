"""A local stand-in for the whole web, so tests never leave the computer.

Every name leads to one local server, and a test says what each address answers and
which numeric address each name has.
"""

import socket
import threading
from collections import defaultdict
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from red_bot import web

PUBLIC = "93.184.216.34"

Answer = Callable[[BaseHTTPRequestHandler], None]


def gives(
    body: str | bytes = "", kind: str | None = "text/html", status: int = 200, **headers
) -> Answer:
    data = body.encode() if isinstance(body, str) else body

    def answer(handler) -> None:
        handler.send_response(status)
        if kind is not None:
            handler.send_header("Content-Type", kind)
        for name, value in headers.items():
            handler.send_header(name.replace("_", "-"), value)
        handler.end_headers()
        handler.wfile.write(data)

    return answer


def moves(where: str, status: int = 302) -> Answer:
    return gives(status=status, Location=where)


def never_answers(handler) -> None:
    handler.server.closing.wait(30)


def drips(before: bytes, pieces: int = 10_000) -> Answer:
    """Sends something, and then one more letter now and then, for a long time."""

    def answer(handler) -> None:
        try:
            handler.wfile.write(before)
            for _ in range(pieces):
                if handler.server.closing.wait(0.02):
                    return
                handler.wfile.write(b"x")
        except OSError:  # the bot left
            pass

    return answer


class _Names:
    """The module `socket`, with another way to find the address of a name."""

    def __init__(self, find: Callable):
        self.getaddrinfo = find

    def __getattr__(self, name: str):
        return getattr(socket, name)


class FakeWeb:
    """What each address answers. The ones that nobody set give an error 404."""

    def __init__(self, monkeypatch):
        self.pages: dict[str, Answer] = {}
        self.asked: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.numbers = defaultdict(lambda: [PUBLIC])  # the numeric addresses of a name
        self.called: list[tuple] = []  # every connection: numeric address and port
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.closing = threading.Event()
        threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        ).start()
        # Only for the bot's reader. The other simulated servers have real names.
        monkeypatch.setattr(web, "socket", _Names(self._find))
        monkeypatch.setattr(web, "_dial", self._dial)
        monkeypatch.setattr(web, "PAUSE", 0.0)

    def _find(self, host, port, *_, **__) -> list[tuple]:
        if not self.numbers[host]:
            raise socket.gaierror
        kind = socket.SOCK_STREAM
        return [
            (socket.AF_INET6 if ":" in n else socket.AF_INET, kind, 6, "", (n, port))
            for n in self.numbers[host]
        ]

    def _dial(self, address: tuple, timeout: float) -> socket.socket:
        self.called.append(address)
        connection = socket.socket()
        connection.settimeout(timeout)
        connection.connect(self.server.server_address)
        return connection

    def close(self) -> None:
        self.server.closing.set()
        self.server.shutdown()
        self.server.server_close()


def _handler(fake: FakeWeb) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            address = f"http://{self.headers['Host']}{self.path}"
            fake.asked.append(address)
            fake.headers.append(dict(self.headers))
            fake.pages.get(address, gives(status=404))(self)

        def log_message(self, *_):
            pass

    return Handler
