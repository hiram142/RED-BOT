"""Calls to one model, against the fake provider."""

import threading
import time
from dataclasses import replace
from http.server import ThreadingHTTPServer

import pytest
import requests
from fake_models import (
    KEY,
    _handler,
    hangs_up,
    never_ends,
    never_starts,
    page,
    refuses,
    says,
    sends,
)
from openai.types.chat import ChatCompletion

from red_bot import models
from red_bot.models import (
    BROKEN,
    CUT,
    EMPTY,
    FILTERED,
    NO_CONNECTION,
    NO_MONEY,
    REFUSED,
    UNFINISHED,
    UNREADABLE,
    Budget,
    ask,
    load,
    load_guide,
    load_search,
)
from red_bot.rules import MOST_PER_QUESTION, MOST_TOKENS

PROMPT = "x" * 1000  # reading it costs 0.004 at most, and a whole call 0.184
MOST = 0.184


@pytest.fixture
def one(three, monkeypatch):
    """A model, and the pauses that the bot made."""
    pauses = []
    monkeypatch.setattr(models.time, "sleep", pauses.append)
    return three[0], pauses


def asked(model, *replies, provider, budget=None):
    provider.next[model.model] = list(replies)
    return ask(model, PROMPT, budget or Budget(10))


# ------------------------------------------------------------------ answers


def test_an_answer_with_its_cost(one, provider):
    budget = Budget(1)
    reply = asked(one[0], says("Hello"), provider=provider, budget=budget)
    assert (reply.text, reply.problem) == ("Hello", None)
    assert (reply.tokens, reply.cost) == (500, 0.01)
    assert budget.left == pytest.approx(0.99)


def test_what_the_provider_receives(one, provider):
    options = {"reasoning": {"effort": "medium"}}
    ask(replace(one[0], options=options), PROMPT, Budget(1))
    assert provider.asked == [
        {
            "model": "maker/one",
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": MOST_TOKENS,
            "reasoning": {"effort": "medium"},
        }
    ]


def test_a_model_with_shorter_answers(one, provider):
    short = replace(one[0], tokens=2000)
    assert short.most(PROMPT) == pytest.approx(0.004 + 0.04)
    ask(short, PROMPT, Budget(1))
    assert provider.asked[0]["max_tokens"] == 2000


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        (says("Half an ans", "length"), CUT),
        (says("", "length"), CUT),  # it used every token to think
        (says("Text", "content_filter"), FILTERED),
        (says("Text", "tool_calls"), UNFINISHED),
        (says("Text", None), UNFINISHED),
        (says("  \n"), EMPTY),
        (sends({"choices": [{"finish_reason": "stop", "message": {}}]}), EMPTY),
    ],
)
def test_an_answer_that_is_not_whole_is_not_used_or_asked_again(
    one, provider, reply, problem
):
    got = asked(one[0], reply, provider=provider)
    assert (got.text, got.problem) == ("", problem)
    assert len(provider.asked) == 1


def test_the_reply_says_how_much_the_model_read(one, provider):
    assert asked(one[0], provider=provider).read == 1000
    assert asked(one[0], says("Text", usage={}), provider=provider).read == 0
    assert asked(one[0], refuses(400), provider=provider).read == 0


def test_what_a_search_tool_found_comes_with_the_reply(one, provider):
    found = [page(1), "not a page", page(2)]
    for reply in (says("Text", links=found), says("Half", "length", links=found)):
        assert asked(one[0], reply, provider=provider).links == tuple(found)


@pytest.mark.parametrize("links", [None, {}, {"a": 1}, "text", 7, True])
def test_a_reply_without_a_list_of_pages_has_none(one, provider, links):
    reply = asked(one[0], says("Text", links=links), provider=provider)
    assert (reply.text, reply.links) == ("Text", ())


def test_a_cut_answer_still_costs(one, provider):
    reply = asked(one[0], says("Half", "length"), provider=provider)
    assert (reply.tokens, reply.cost) == (500, 0.01)


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b"null",
        {},
        {"error": "text"},
        {"choices": [{}]},
        {"choices": [{"message": None, "finish_reason": "stop"}]},
        {"choices": ["text"]},
        {"choices": [{"message": {"content": ["text"]}, "finish_reason": "stop"}]},
    ],
)
def test_a_reply_in_another_format_counts_as_the_worst_case(one, provider, body):
    reply = asked(one[0], sends(body), provider=provider)
    assert reply.problem == UNREADABLE
    assert reply.cost == pytest.approx(MOST)
    assert len(provider.asked) == 1


# ------------------------------------------------------------- errors that may pass


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 529])
def test_an_error_that_may_pass_gets_four_more_tries(one, provider, status):
    model, pauses = one
    assert asked(model, *[refuses(status)] * 4, provider=provider).problem is None
    assert len(provider.asked) == 5
    assert pauses == [0, 5, 20, 60, 120]
    provider.asked.clear()
    reply = asked(model, *[refuses(status)] * 5, provider=provider)
    assert reply.problem == REFUSED.format(status=status)
    assert len(provider.asked) == 5


@pytest.mark.parametrize("status", [302, 400, 401, 402, 403, 404, 422])
def test_any_other_error_is_final_and_free(one, provider, status):
    reply = asked(one[0], refuses(status), provider=provider)
    assert reply.problem == REFUSED.format(status=status)
    assert reply.cost == 0
    assert len(provider.asked) == 1


def test_a_server_error_can_cost_the_reading(one, provider):
    reply = asked(one[0], refuses(503), refuses(503), provider=provider)
    assert reply.cost == pytest.approx(2 * 0.004 + 0.01)


@pytest.mark.parametrize(
    "broken",
    [
        says("Half", "error"),
        says("Half", "stop", error={"code": 502}),
        sends({"error": {"code": 502}, "usage": {}}),
        sends({"error": {"code": 502}, "choices": []}),
    ],
)
def test_a_failure_halfway_gets_another_try(one, provider, broken):
    assert asked(one[0], broken, provider=provider).problem is None
    assert len(provider.asked) == 2
    assert asked(one[0], *[broken] * 5, provider=provider).problem == BROKEN


def test_a_final_error_after_the_status_is_not_tried_again(one, provider):
    reply = asked(one[0], sends({"error": {"code": 400}}), provider=provider)
    assert reply.problem == BROKEN
    assert len(provider.asked) == 1


@pytest.mark.parametrize(
    ("header", "expected"),
    [("40", [0, 40, 20]), ("1", [0, 5, 20]), ("Fri, 25 Dec 2026", [0, 5, 20])],
)
def test_it_waits_what_the_provider_asks(one, provider, header, expected):
    model, pauses = one
    replies = [refuses(429, Retry_After=header), refuses(429)]
    asked(model, *replies, provider=provider)
    assert pauses == expected


def test_it_does_not_wait_longer_than_its_patience(one, provider):
    replies = [refuses(429, Retry_After="601")]
    reply = asked(one[0], *replies, provider=provider)
    assert reply.problem == REFUSED.format(status=429)
    assert len(provider.asked) == 1


def test_a_call_can_have_less_patience(one, provider):
    provider.next["maker/one"] = [refuses(429, Retry_After="30")] * 9
    ask(one[0], PROMPT, Budget(1), patience=20)
    assert len(provider.asked) == 1


def test_a_lost_connection_counts_as_the_worst_case(one, provider):
    reply = asked(one[0], hangs_up, provider=provider)
    assert reply.problem is None
    assert reply.cost == pytest.approx(MOST + 0.01)
    reply = asked(one[0], *[hangs_up] * 5, provider=provider)
    assert reply.problem == NO_CONNECTION
    assert reply.cost == pytest.approx(5 * MOST)


@pytest.mark.parametrize("stuck", [never_ends, never_starts])
def test_an_answer_that_does_not_come_is_abandoned(one, provider, monkeypatch, stuck):
    monkeypatch.setattr(models, "PATIENCE", 0.3)
    start = time.monotonic()
    reply = asked(one[0], stuck, provider=provider)
    assert time.monotonic() - start < 5
    assert reply.problem == NO_CONNECTION
    assert len(provider.asked) == 1


def test_a_connection_that_never_starts_is_tried_again(one, monkeypatch):
    """Nothing was sent, so these tries are free."""
    tries = []

    def connect(*_, **__):
        tries.append(1)
        raise OSError

    monkeypatch.setattr("urllib3.util.connection.create_connection", connect)
    reply = ask(one[0], PROMPT, Budget(MOST))
    assert reply.problem == NO_CONNECTION
    assert len(tries) == 3


# -------------------------------------------------------------------- money


@pytest.mark.parametrize(
    ("usage", "tokens", "cost"),
    [
        ({"prompt_tokens": 1000, "completion_tokens": 500}, 500, 0.014),
        # The reasoning is only in the total.
        (
            {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 3500},
            2500,
            0.054,
        ),
        ({"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0}, 500, 0),
        ({"completion_tokens": 500}, 0, MOST),
        ({}, 0, MOST),
    ],
)
def test_the_cost_when_the_provider_does_not_say_it(one, provider, usage, tokens, cost):
    reply = asked(one[0], says("Text", usage=usage), provider=provider)
    assert reply.text == "Text"
    assert reply.tokens == tokens
    assert reply.cost == pytest.approx(cost)


def test_no_text_has_more_tokens_than_bytes(one):
    assert one[0].reading("ñ" * 500_000) == pytest.approx(4)
    assert one[0].most("") == pytest.approx(0.18)


def test_the_bot_can_know_better_how_much_a_model_reads(one, provider):
    """The provider counts tokens, and most texts have fewer than bytes."""
    model, most = one[0], 0.18 + 0.001
    assert model.most(250) == pytest.approx(most)
    for reply in (hangs_up, sends(b"not json"), says("Text", usage={})):
        provider.next[model.model] = [reply]
        budget = Budget(most)
        assert ask(model, PROMPT, budget, size=250).cost == pytest.approx(most)
        assert budget.left == pytest.approx(0)
    provider.next[model.model] = [refuses(500), refuses(400)]
    assert ask(model, PROMPT, Budget(1), size=250).cost == pytest.approx(0.001)
    assert ask(model, PROMPT, Budget(most), size=251).problem == NO_MONEY
    assert ask(model, PROMPT, Budget(0.18), size=0).problem is None


@pytest.mark.parametrize(
    ("said", "cost"),
    [
        ({"cost": 0.05}, 0.05),
        # Without the fee in its cost, or without a cost, ours counts.
        ({"cost": 0.01}, 0.004 + 0.01 + 0.007),
        ({"cost": 0}, 0.004 + 0.01 + 0.007),
        ({}, 0.004 + 0.01 + 0.007),
    ],
)
def test_the_fee_of_a_tool_always_counts(one, provider, said, cost):
    model = replace(one[0], fee=0.007)
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, **said}
    reply = asked(model, says("Text", usage=usage), provider=provider)
    assert reply.cost == pytest.approx(cost)


def test_the_fee_is_part_of_the_worst_case(one, provider):
    model = replace(one[0], fee=0.007)
    assert model.most(PROMPT) == pytest.approx(MOST + 0.007)
    assert asked(model, provider=provider, budget=Budget(MOST)).problem == NO_MONEY
    for reply in (hangs_up, sends(b"not json"), says("Text", usage={})):
        got = asked(model, reply, provider=provider, budget=Budget(MOST + 0.007))
        assert got.cost == pytest.approx(MOST + 0.007)
    # A tool can fail after the model wrote something.
    got = asked(model, refuses(500), refuses(400), provider=provider)
    assert got.cost == pytest.approx(MOST + 0.007)
    assert asked(model, refuses(400), provider=provider).cost == 0


def test_a_call_that_could_go_over_the_limit_is_not_made(one, provider):
    reply = asked(one[0], provider=provider, budget=Budget(MOST - 0.001))
    assert (reply.problem, reply.cost) == (NO_MONEY, 0)
    assert provider.asked == []
    exact = asked(one[0], provider=provider, budget=Budget(MOST))
    assert exact.problem is None


def test_another_try_also_needs_its_money(one, provider):
    budget = Budget(1.5 * MOST)
    reply = asked(one[0], hangs_up, provider=provider, budget=budget)
    assert reply.problem == NO_CONNECTION
    assert len(provider.asked) == 1
    assert budget.left == pytest.approx(0.5 * MOST)


def test_calls_at_the_same_time_share_the_limit(three, provider):
    """Two worst cases fit. The third model must wait for money that never comes."""
    budget, together = Budget(2.5 * MOST), threading.Barrier(2, timeout=5)

    def slow(handler, body):
        together.wait()  # both calls are inside at once
        says("Text", usage={})(handler, body)

    for model in three:
        provider.next[model.model] = [slow]
    replies = {}
    threads = [
        threading.Thread(
            target=lambda m=m: replies.update({m.name: ask(m, PROMPT, budget)})
        )
        for m in three
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    problems = [reply.problem for reply in replies.values()]
    assert sorted(problems, key=str) == [None, None, NO_MONEY]
    assert len(provider.asked) == 2
    assert budget.left == pytest.approx(0.5 * MOST)


# --------------------------------------------------------------------- keys


def test_the_key_does_not_follow_to_another_address(one, provider):
    other = ThreadingHTTPServer(("127.0.0.1", 0), _handler(provider))
    threading.Thread(target=other.serve_forever, args=(0.01,), daemon=True).start()
    away = f"http://127.0.0.1:{other.server_port}/api/v1/chat/completions"
    reply = asked(one[0], refuses(307, Location=away), provider=provider)
    other.shutdown()
    other.server_close()
    assert reply.problem == REFUSED.format(status=307)
    assert len(provider.asked) == 1


def test_a_key_pasted_with_spaces_works(one, provider, monkeypatch):
    monkeypatch.setenv("FAKE_KEY", f" {KEY}\n")
    assert asked(one[0], provider=provider).problem is None


def test_problems_never_quote_the_provider(one, provider):
    replies = [refuses(400), sends(b"private text"), says("private text", "length")]
    for reply in replies:
        got = asked(one[0], reply, provider=provider)
        assert "private" not in repr(got)


def test_the_fake_provider_speaks_the_official_format(one, provider):
    url, headers = (
        f"{provider.url}/chat/completions",
        {"Authorization": f"Bearer {KEY}"},
    )
    asked = {"model": "maker/one", "messages": [{"role": "user", "content": PROMPT}]}
    body = requests.post(url, json=asked, headers=headers, timeout=5).json()
    found = ChatCompletion.model_validate(body)
    assert found.choices[0].finish_reason == "stop"
    assert found.usage.completion_tokens == 500


# -------------------------------------------------------- the models of the team


def test_the_agreed_limits():
    assert MOST_PER_QUESTION == 0.75
    assert MOST_TOKENS == 9000


def test_the_agreed_models():
    team = load()
    assert len({model.name for model in team}) == 3
    assert len({model.model.split("/")[0] for model in team}) == 3  # three makers
    opus = next(m for m in team if m.model == "anthropic/claude-opus-5.6")
    assert opus.options["reasoning"] == {"effort": "medium"}


def test_the_agreed_guide():
    """The same model as one of the three, with short answers."""
    guide = load_guide()
    assert guide.model == "openai/gpt-6.2-sol" and guide.tokens == 2000
    assert guide.options["reasoning"] == {"effort": "low"}
    assert guide.most("x" * 20_000) < 0.075


def test_the_agreed_helper_that_searches_the_web():
    """A cheap model, because the bot only uses it to make the search."""
    helper = load_search()
    assert (helper.model, helper.fee) == ("openai/gpt-6-luna", 0.007)
    assert helper.options["reasoning"] == {"effort": "low"}
    assert helper.tokens == 2000


def test_a_file_with_only_the_models_that_forecast(tmp_path):
    file = tmp_path / "models.toml"
    file.write_text("models = []")
    assert load_guide(file) is None
    assert load_search(file) is None


def test_no_provider_can_charge_more_than_what_is_kept_aside():
    for model in [*load(), load_guide(), load_search()]:
        assert model.url == "https://openrouter.ai/api/v1"
        price = {"prompt": model.input, "completion": model.output}
        assert model.options["provider"]["max_price"] == price


def test_the_three_worst_cases_fit_with_a_long_question():
    assert sum(model.most("x" * 20_000) for model in load()) <= MOST_PER_QUESTION


def test_the_file_has_names_of_keys_and_not_keys():
    for model in [*load(), load_guide(), load_search()]:
        assert model.key == "OPENROUTER_API_KEY"
    assert "sk-" not in models.FILE.read_text()
