"""The check of the real web search, here with the simulated one."""

import pytest
from fake_models import finds, page, refuses

import try_search


@pytest.fixture
def check(helper, monkeypatch):
    monkeypatch.setattr("red_bot.models.time.sleep", lambda _: None)
    return lambda: try_search.main(helper)


def test_one_search(check, provider, capsys):
    assert check() == 0
    assert len(provider.asked) == 1
    said = capsys.readouterr().out
    assert said == "ok    one search: 5 results, 379 bytes, 0.0075 dollars at most\n"


@pytest.mark.parametrize(
    "answer, reason",
    [
        (refuses(402), "the provider refused with error 402, 0.0000 dollars"),
        (finds(), "0 results"),
        (finds(page(1, url="https://finance.yahoo.com/")), "0 results"),
    ],
)
def test_a_search_without_results_is_a_failure(
    check, provider, helper, capsys, answer, reason
):
    provider.next[helper.model] = [answer]
    assert check() == 1
    assert f"FAIL  one search: {reason}" in capsys.readouterr().out


def test_it_needs_the_key(check, provider, helper, monkeypatch, capsys):
    monkeypatch.setenv(helper.key, " ")
    assert check() == 2 and provider.asked == []
    assert f"{helper.key} is not set" in capsys.readouterr().out


def test_it_uses_the_helper_of_the_team(monkeypatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert try_search.main() == 2
    assert "OPENROUTER_API_KEY is not set" in capsys.readouterr().out
