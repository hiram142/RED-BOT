"""A local stand-in for AskNews, so tests never spend credits.

Fields, limits and errors follow its documentation and its own Python package (December
2026). A test checks its answers with that package.
"""

import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from fake_models import answer

KEY = "news-key-that-must-stay-private"

Reply = Callable[[BaseHTTPRequestHandler, dict], None]


def article(number: int, day: str = "2026-12-25", **extra) -> dict:
    """An article with all the fields that the package needs."""
    return {
        "article_url": f"https://news.example/{number}",
        "article_id": str(UUID(int=number)),
        "classification": ["Politics"],
        "country": "US",
        "source_id": "The Example",
        "page_rank": 100,
        "domain_url": "news.example",
        "eng_title": f"Title {number}",
        "title": f"Título {number}",
        "entities": {},
        "keywords": ["word"],
        "language": "es",
        "pub_date": f"{day}T12:30:00+00:00",
        "summary": f"Summary {number}.",
        "key_points": [f"First point of {number}.", "Second point."],
        "sentiment": 0,
        "as_string_key": str(number),
        **extra,
    }


def finds(*articles: dict, **extra) -> Reply:
    def reply(handler, asked: dict) -> None:
        cost = 1 if int(asked["hours_back"]) <= 48 else 5
        body = {"as_dicts": list(articles), "as_string": None, "offset": 10}
        body |= {"hit_cache": False, "usage": {"credits": cost}}
        answer(handler, 200, {**body, **extra})

    return reply


class FakeNews:
    def __init__(self):
        self.next: list[Reply] = []  # in order. After them, it finds two articles
        self.asked: list[dict] = []  # what every search asked for
        self.keys: list[str] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.server.closing = threading.Event()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def words(self) -> list[str]:
        return [asked["query"] for asked in self.asked]

    def close(self) -> None:
        self.server.closing.set()
        self.server.shutdown()
        self.server.server_close()


def refuses(status: int, **headers: str) -> Reply:
    body = {"code": status * 1000, "detail": "private text"}
    return lambda handler, _: answer(handler, status, body, headers)


def _is_allowed(asked: dict) -> bool:
    """The limits of the plan and of the documentation."""
    return (
        asked.keys()
        <= {"query", "hours_back", "method", "n_articles", "return_type", "try_cache"}
        and 1 <= int(asked["n_articles"]) <= 10
        and 1 <= int(asked["hours_back"]) <= 3840
        and asked["method"] in ("nl", "kw", "both")
        and asked["return_type"] in ("string", "dicts", "both")
        and asked["try_cache"] in ("1h", "6h", "12h", "24h", "3d", "7d")
    )


def _handler(service: FakeNews) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parts = urlsplit(self.path)
            given = parse_qs(parts.query, keep_blank_values=True)
            asked = {name: " ".join(values) for name, values in given.items()}
            service.asked.append(asked)
            service.keys.append(self.headers.get("Authorization"))
            if parts.path != "/v1/news/search":
                return refuses(404)(self, asked)
            if service.keys[-1] != f"Bearer {KEY}":
                return refuses(401)(self, asked)
            if not _is_allowed(asked):
                return refuses(400)(self, asked)
            number = 2 * len(service.asked)
            usual = finds(article(number), article(number + 1, "2026-11-30"))
            return (service.next.pop(0) if service.next else usual)(self, asked)

        def log_message(self, *_):
            pass

    return Handler
