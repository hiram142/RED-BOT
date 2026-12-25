"""A local stand-in for the Metaculus API, so tests never touch the real site.

Paths, fields and rejection rules follow the Metaculus API documentation and its
open source code (github.com/Metaculus/metaculus, December 2026).
"""

import json
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

TOKEN = "token-that-must-stay-private"
ME = 777
TEST_AREA = {"id": 32977, "type": "tournament", "slug": "bot-testing-area"}
SEASON = {"id": 33121, "type": "tournament", "slug": "fall-futureeval-2026"}

FORECAST, COMMENT = "questions/forecast", "comments/create"
NOTE = "RED-BOT spending"  # the comments where the bot notes its money, told apart here


# ---------------------------------------------------------------- posts


def post(number: int, kind: str, tournament: dict = TEST_AREA, **extra) -> dict:
    """A post with one question, as the API returns it."""
    question = {
        "id": number + 5000,
        "title": f"Question {number}",
        "type": kind,
        "status": "open",
        "description": "Background",
        "resolution_criteria": "Criteria",
        "fine_print": "",
        "open_time": "2026-12-01T00:00:00Z",
        "cp_reveal_time": "2027-01-01T00:00:00Z",
        "scheduled_close_time": "2027-03-01T00:00:00Z",
        "scheduled_resolve_time": "2027-03-02T00:00:00Z",
        "actual_resolve_time": None,
        "resolution": None,
        "label": None,
        "unit": None,
        "group_variable": "",
        "options": None,
        "scaling": {},
        "question_weight": 1.0,
        "include_bots_in_aggregates": True,
        "aggregations": {"recency_weighted": {"history": None, "latest": None}},
        "my_forecasts": {"history": [], "latest": None, "score_data": {}},
    }
    if kind == "multiple_choice":
        question["options"] = extra.get("options", ["Red", "Green", "Blue"])
        question["all_options_ever"] = question["options"]
        question["options_history"] = [["0001-01-01T00:00:00", question["options"]]]
    if kind in ("numeric", "discrete", "date"):
        question |= _range_fields(kind, **extra)
    return {
        "id": number,
        "title": question["title"],
        "status": "open",
        "published_at": "2026-12-01T00:00:00Z",
        "nr_forecasters": 3,
        "forecasts_count": 5,
        "question": question,
        "projects": {
            "tournament": [tournament],
            "default_project": tournament,
            "category": [],
        },
    }


def _range_fields(
    kind: str,
    limits: tuple[float, float] | None = None,
    outcomes: int | None = None,
    zero_point: float | None = None,
    open_low: bool = True,
    open_high: bool = True,
) -> dict:
    low, high = limits or ((1.77e9, 1.80e9) if kind == "date" else (0.0, 100.0))
    outcomes = outcomes or (10 if kind == "discrete" else 200)
    places = np.linspace(0, 1, outcomes + 1)
    if zero_point is not None:
        ratio = (high - zero_point) / (low - zero_point)
        places = (ratio**places - 1) / (ratio - 1)
    edges = (low + (high - low) * places).tolist()
    whole = [low, high]
    if kind == "discrete":  # people see the middle of the first and the last bucket
        whole = [sum(edges[:2]) / 2, sum(edges[-2:]) / 2]
    ends = {"open_lower_bound": open_low, "open_upper_bound": open_high}
    size = {"inbound_outcome_count": outcomes}
    scaling = {
        "range_min": low,
        "range_max": high,
        "nominal_min": whole[0],
        "nominal_max": whole[1],
        "zero_point": zero_point,
        "continuous_range": edges,
    }
    return {**ends, **size, "unit": "units", "scaling": {**scaling, **ends, **size}}


def group(number: int, *posts: dict) -> dict:
    """One post that holds several questions."""
    outside = {k: v for k, v in posts[0].items() if k != "question"}
    texts = {"description": "Background", "resolution_criteria": "", "fine_print": ""}
    inside = {"id": number, **texts, "questions": [p["question"] for p in posts]}
    return {**outside, "id": number, "title": "Group", "group_of_questions": inside}


def conditional(number: int, *posts: dict) -> dict:
    """One post with two questions that depend on the result of another."""
    outside = {k: v for k, v in posts[0].items() if k != "question"}
    parts = ("condition", "condition_child", "question_yes", "question_no")
    inside = {part: p["question"] for part, p in zip(parts, posts, strict=True)}
    return {**outside, "id": number, "title": "Conditional", "conditional": inside}


def questions_in(post: dict) -> list[dict]:
    if "group_of_questions" in post:
        return post["group_of_questions"]["questions"]
    if "conditional" in post:
        return [post["conditional"]["question_yes"], post["conditional"]["question_no"]]
    return [post["question"]]


def kind_of(post: dict) -> str:
    for kind in ("group_of_questions", "conditional"):
        if kind in post:
            return kind
    return post["question"]["type"]


# ------------------------------------------------------------ forecasts


def rejection(question: dict, sent: dict) -> str | None:
    """Why the real site would refuse this forecast, or None."""
    if question["type"] == "binary":
        p = sent.get("probability_yes")
        return None if p is not None and 0.001 <= p <= 0.999 else f"bad value {p}"
    if question["type"] == "multiple_choice":
        given = sent.get("probability_yes_per_category") or {}
        if set(given) != set(question["options"]):
            return f"options do not match: {given}"
        if not all(0.001 <= p <= 0.999 for p in given.values()):
            return f"option out of range: {given}"
        return None if np.isclose(sum(given.values()), 1) else f"bad sum: {given}"

    outcomes = question["inbound_outcome_count"]
    cdf = np.round(sent.get("continuous_cdf") or [], 10)
    if len(cdf) != outcomes + 1:
        return f"wrong length: {len(cdf)}"
    steps = np.round(np.diff(cdf), 9)
    if min(steps) < np.round(0.01 / outcomes, 9) or max(steps) > 0.2 * 200 / outcomes:
        return f"bad steps: {steps.tolist()}"
    low_ok = cdf[0] >= 0.001 if question["open_lower_bound"] else cdf[0] == 0
    high_ok = cdf[-1] <= 0.999 if question["open_upper_bound"] else cdf[-1] == 1
    return None if low_ok and high_ok else f"bad ends: {cdf[0]} {cdf[-1]}"


def store(question: dict, sent: dict) -> None:
    if question["type"] == "binary":
        values = [1 - sent["probability_yes"], sent["probability_yes"]]
    elif question["type"] == "multiple_choice":
        values = [sent["probability_yes_per_category"][o] for o in question["options"]]
    else:
        values = [round(p, 10) for p in sent["continuous_cdf"]]
    saved = {"start_time": time.time(), "end_time": None, "forecast_values": values}
    question["my_forecasts"]["history"].append(saved)
    question["my_forecasts"]["latest"] = saved


# ----------------------------------------------------------------- site


class FakeSite:
    def __init__(
        self,
        posts: list[dict],
        is_bot: bool = True,
        strays: bool = False,
        page: int = 100,
    ):
        self.posts = {p["id"]: p for p in posts}
        self.is_bot = is_bot
        self.strays = strays  # also return posts from other tournaments
        self.page = page  # the most posts that one request can get
        self.comments: list[dict] = []
        self.asked: list[str] = []  # the path of every GET that arrived, in order
        # Every POST that arrived, in order. The next ones have a path or NOTE as key.
        self.sent: list[tuple[str, dict]] = []
        self.refuse: dict[str, list[int]] = defaultdict(list)  # errors. 0: no error
        self.forgets: str | None = None  # says yes, but keeps nothing
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        # It looks 100 times a second if it has to stop, so tests end quickly.
        threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        ).start()

    def paths(self) -> list[str]:
        return [path for path, _ in self.sent]

    def notes(self) -> list[dict]:
        return [c for c in self.comments if c["text"].startswith(NOTE)]

    def explanations(self) -> list[dict]:
        return [c for c in self.comments if not c["text"].startswith(NOTE)]

    def question(self, number: int) -> dict:
        every = [q for p in self.posts.values() for q in questions_in(p)]
        return next(q for q in every if q["id"] == number)

    def get(self, path: str, query: dict) -> tuple[int, dict]:
        self.asked.append(path)
        if path == "users/me":
            return 200, {"id": ME, "username": "RED-BOT", "is_bot": self.is_bot}
        if path == "posts":
            found = [p for p in self.posts.values() if self._matches(p, query)]
            return 200, self._cut(found, query)
        if path.startswith("posts/"):
            return 200, self.posts[int(path.split("/")[1])]
        if path == "comments":
            if query.get("author") != [str(ME)]:
                return 403, {"detail": "Please use your own user ID."}
            private = query.get("is_private") == ["true"]
            here = [c for c in self.comments if str(c["on_post"]) == query["post"][0]]
            return 200, self._cut(
                [c for c in here if c["is_private"] == private], query
            )
        return 404, {"detail": "Not found."}

    def _cut(self, posts: list[dict], query: dict) -> dict:
        """One page, newest first. The real site does not count what it has, so it
        links to a next page every time, even after the last one."""
        start = int(query.get("offset", ["0"])[0])
        end = start + min(int(query.get("limit", ["20"])[0]), self.page)
        ordered = sorted(posts, key=lambda p: p["id"], reverse=True)
        link = f"{self.url}/posts/?offset={end}"
        return {"next": link, "previous": None, "results": ordered[start:end]}

    def _matches(self, post: dict, query: dict) -> bool:
        if kind_of(post) not in query["forecast_type"]:
            return False
        if post["status"] not in query.get("statuses", [post["status"]]):
            return False
        home = post["projects"]["default_project"]
        asked = query["tournaments"]
        return self.strays or home["slug"] in asked or str(home["id"]) in asked

    def post(self, path: str, body) -> tuple[int, dict]:
        note = path == COMMENT and body["text"].startswith(NOTE)
        name = NOTE if note else path
        self.sent.append((name, body))
        if self.refuse[name] and (status := self.refuse[name].pop(0)):
            # The real site repeats the rejected values in its error messages.
            return status, {"detail": f"refused {json.dumps(body)}"}
        if name == self.forgets:
            return 201, {}
        if path == FORECAST:
            for sent in body:
                question = self.question(sent["question"])
                if reason := rejection(question, sent):
                    return 400, {"detail": reason}
                store(question, sent)
            return 201, {}
        if path == COMMENT:
            # A comment shows the latest forecast, except on grouped questions.
            question = self.posts[body["on_post"]].get("question")
            shown = question and question["my_forecasts"]["latest"]
            wanted = body.get("included_forecast")
            number = len(self.comments) + 1
            stored = {**body, "id": number, "included_forecast": wanted and shown}
            self.comments.append(stored)
            return 201, {"id": number}
        return 404, {"detail": "Not found."}


def _handler(site: FakeSite) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            self.answer(site.get, url.path, parse_qs(url.query))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.answer(site.post, self.path, body)

        def answer(self, method, path: str, given) -> None:
            if self.headers.get("Authorization") == f"Token {TOKEN}":
                status, body = method(path.strip("/"), given)
            else:
                status, body = 403, {"detail": "Authentication was not provided."}
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    return Handler
