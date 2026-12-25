"""Everything RED-BOT says to Metaculus goes through this class."""

import asyncio
import logging
import time
from typing import Any

import requests
from forecasting_tools import ApiFilter, MetaculusClient
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
)

from red_bot.forecasts import Payload
from red_bot.rules import require_allowed

API_URL = "https://www.metaculus.com/api"
logger = logging.getLogger(__name__)


class Site(MetaculusClient):
    """The library's client, plus the reads needed to confirm what was published."""

    def __init__(self, token: str, base_url: str = API_URL, pause: float = 3.5):
        # base_url is always explicit: otherwise an environment variable could
        # send the token to another server.
        super().__init__(
            base_url=base_url,
            token=token,
            sleep_seconds_between_requests=pause,
            sleep_jitter_seconds=1 if pause else 0,
        )
        self._account: dict[str, Any] | None = None

    def account(self) -> dict[str, Any]:
        if self._account is None:
            self._account = self._read("/users/me/")
        return self._account

    def open_questions(self, tournament: str) -> list[MetaculusQuestion]:
        """Every open question. On its own, the library stops after 100 posts.

        The site never says which page is the last one, so this asks until a page
        brings nothing new. Each page starts after the posts already found, so a
        post that could not be read makes two pages overlap and leaves no gap.
        """
        require_allowed(tournament)
        found: dict[int, MetaculusQuestion] = {}
        while True:
            posts = {question.id_of_post for question in found.values()}
            try:
                page = self._open_page(tournament, start=len(posts))
            except requests.RequestException:
                if not found:
                    raise
                # Better to go on with these than to lose the whole run.
                logger.warning("the list of open questions is not complete")
                return list(found.values())
            new = {q.id_of_question: q for q in page if q.id_of_question not in found}
            if not new:
                return list(found.values())
            found |= new

    def _open_page(self, tournament: str, start: int) -> list[MetaculusQuestion]:
        wanted = ApiFilter(
            allowed_tournaments=[tournament],
            allowed_statuses=["open"],
            group_question_mode="unpack_subquestions",
            other_url_parameters={"offset": start},
        )
        return asyncio.run(self.get_questions_matching_filter(wanted))

    def send_forecast(self, question: MetaculusQuestion, payload: Payload) -> None:
        if isinstance(question, BinaryQuestion):
            send = self.post_binary_question_prediction
        elif isinstance(question, MultipleChoiceQuestion):
            send = self.post_multiple_choice_question_prediction
        else:
            send = self.post_numeric_question_prediction
        send(question.id_of_question, payload)

    def has_my_comment(self, post_id: int) -> bool:
        """Bot comments start private and become public, so both kinds count."""
        mine = {"post": post_id, "author": self.account()["id"], "limit": 1}
        return any(
            self._read("/comments/", {**mine, "is_private": private})["results"]
            for private in ("true", "false")
        )

    def has_my_forecast(
        self, question: MetaculusQuestion, payload: Payload, read_again: bool = True
    ) -> bool:
        """Whether the forecast that the site keeps for this question is this one.

        With read_again=False, it looks at what the list of questions already said.
        """
        if not read_again:
            return _same(_active_forecast(question), _as_stored(question, payload))
        found = self.get_question_by_post_id(
            question.id_of_post, group_question_mode="unpack_subquestions"
        )
        return any(
            _same(_active_forecast(other), _as_stored(question, payload))
            for other in (found if isinstance(found, list) else [found])
            if other.id_of_question == question.id_of_question
        )

    def _read(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._sleep_between_requests()
        response = requests.get(
            self.base_url + path,
            params=params,
            headers={"Authorization": f"Token {self.token}"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()


def _active_forecast(question: MetaculusQuestion) -> list[float | None] | None:
    """My forecast, as the site returned it with the question.

    None if there is none, or if it ended: a withdrawn forecast stays in the
    history, but it no longer scores.
    """
    mine = question.api_json["question"].get("my_forecasts") or {}
    latest = mine.get("latest") or {}
    end = latest.get("end_time")
    ended = end is not None and end <= time.time()
    return None if ended else latest.get("forecast_values")


def _as_stored(question: MetaculusQuestion, payload: Payload) -> list[float]:
    if isinstance(question, BinaryQuestion):
        return [1 - payload, payload]
    if isinstance(question, MultipleChoiceQuestion):
        return [payload[option] for option in question.options]
    return payload


def _same(stored: list[float | None] | None, sent: list[float]) -> bool:
    # The site keeps a null for each option that was removed from a question.
    kept = [value for value in stored or [] if value is not None]
    return len(kept) == len(sent) and all(abs(a - b) < 1e-6 for a, b in zip(kept, sent))
