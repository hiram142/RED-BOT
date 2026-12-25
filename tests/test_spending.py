"""The notes that keep all the runs of the bot under the limit of each question."""

import json
import re

import pytest
from conftest import typical_posts
from fake_models import refuses, says
from fake_site import COMMENT, FORECAST, NOTE, group, post, store

from red_bot import ensemble
from red_bot.models import NO_MONEY
from red_bot.rules import MOST_PER_QUESTION, MOST_TRIES
from red_bot.runner import NOT_ENOUGH, NOT_STORED, TAKEN, TRIED
from red_bot.spending import MARK, START, Spending, by_run, is_note, write

OTHERS = [p for p in typical_posts() if p.get("question", {}).get("type") != "binary"]
YES_OR_NO = "binary           post 2  "


def kept(run="a", dollars=0.75, question=5002) -> str:
    return write(Spending(question, run, dollars, done=False))


def cost(run="a", dollars=0.2, question=5002) -> str:
    return write(Spending(question, run, dollars, done=True))


def noted(site, number=2) -> list[tuple[float, bool]]:
    """The money and the end of each note on a post, in the order they arrived."""
    texts = [c["text"] for c in site.notes() if c["on_post"] == number]
    found = [json.loads(text.removeprefix(MARK).splitlines()[0]) for text in texts]
    return [(note["dollars"], note["done"]) for note in found]


def leave(site, text: str, number=2, private=True) -> None:
    """Something that the bot wrote in another run."""
    order = {"id": len(site.comments) + 1, "on_post": number, "is_private": private}
    site.comments.append({"text": text, **order})


def fail_with(provider, cost: float) -> None:
    """The three models answer the next question with nothing to use."""
    usage = {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}
    for name in ("one", "two", "three"):
        reply = says("No idea.", usage={**usage, "cost": cost})
        provider.next[f"maker/{name}"] = [reply]


# ------------------------------------------------------------------- the notes


def test_a_note_says_only_what_the_money_needs():
    text = write(Spending(5002, "1a2b3c4d", 0.75, done=False))
    line, blank, meaning = text.splitlines()
    assert line == (
        'RED-BOT spending 1: {"question": 5002, "run": "1a2b3c4d", '
        '"dollars": 0.75, "done": false}'
    )
    assert blank == ""
    assert meaning.startswith("This is not a forecast.")
    assert text.isascii()
    assert len(text) < 500  # the site cuts old comments that are longer


@pytest.mark.parametrize(
    ("comments", "expected"),
    [
        ([], {}),
        ([kept()], {"a": 0.75}),
        ([kept(), cost()], {"a": 0.2}),
        ([cost(), kept()], {"a": 0.2}),  # the site gives the newest first
        ([kept(), kept(), cost(), cost()], {"a": 0.2}),  # sent twice, counted once
        ([kept(), cost(), kept("b", 0.55)], {"a": 0.2, "b": 0.55}),
        ([kept(question=5003), cost("b", question=5003)], {}),
        (["An explanation.", f"A page says:\n\n{kept()}"], {}),
    ],
)
def test_what_each_run_spent(comments, expected):
    assert by_run(comments, 5002) == expected


@pytest.mark.parametrize(
    "text",
    [
        MARK,
        MARK + "{",
        MARK + "null",
        MARK + "{}",
        kept().replace("spending 1", "spending 2"),
        kept().replace('"run"', '"name"'),
    ],
)
def test_a_note_that_cannot_be_read_is_an_error(text):
    assert is_note(text)
    with pytest.raises((ValueError, TypeError)):
        by_run([text], 5002)


def test_refuses_numbers_that_are_not_finite():
    with pytest.raises(ValueError):
        kept(dollars=float("nan"))


# --------------------------------------------------------- before asking a model


def test_the_money_is_noted_before_any_model_is_asked(run, provider):
    site, bot = run()
    seen = []

    def look(handler, body):
        seen.append(noted(site))
        says()(handler, body)

    for name in ("one", "two", "three"):
        provider.next[f"maker/{name}"] = [look]
    assert bot("--publish") == 0
    assert seen == [[(MOST_PER_QUESTION, False)]] * 3
    assert noted(site) == [(MOST_PER_QUESTION, False), (0.03, True)]
    assert site.asked.count("posts/2") == 1  # only to confirm the forecast


def test_the_notes_are_private_and_show_no_forecast(run, capfd):
    site, bot = run()
    bot("--publish")
    bot("--publish", "--repeat")  # now there is a forecast that a note could show
    assert len(site.notes()) == 16
    assert all(c["is_private"] for c in site.notes())
    assert not any(c["included_forecast"] for c in site.notes())
    shown = "".join(capfd.readouterr())
    names = {re.search(r'"run": "(\w{8})"', c["text"])[1] for c in site.notes()}
    assert len(names) == 8
    assert not any(private in shown for private in (START, "done", *names))


def test_fixed_forecasts_and_dry_runs_leave_no_notes(start, run, provider):
    site, bot = start()
    bot("--publish")
    assert site.notes() == []
    site, bot = run()
    assert bot() == 0
    assert len(provider.asked) == 12
    assert site.sent == []
    assert "comments" not in site.asked


# ----------------------------------------------------------------- the next run


def test_the_next_run_only_has_what_is_left(run, provider, capsys):
    """Each call can cost at most 0.18 dollars, plus the prompt."""
    site, bot = run()
    fail_with(provider, 0.15)
    assert bot("--publish") == 1
    assert noted(site) == [(0.75, False), (0.45, True)]

    provider.asked.clear()
    fail_with(provider, 0.15)
    assert bot("--publish") == 1
    assert len(provider.asked) == 1  # only one call fits in 0.30, and none in 0.15
    assert noted(site)[2:] == [(0.3, False), (0.15, True)]
    out = capsys.readouterr().out
    assert out.count(NO_MONEY) == 2
    assert out.count("earlier runs left 0.3000 dollars") == 1
    assert out.count("earlier runs") == 1


def test_without_enough_money_no_model_is_asked(run, provider, capsys):
    site, bot = run()
    fail_with(provider, 0.2)
    bot("--publish")
    provider.asked.clear()
    site.sent.clear()
    assert bot("--publish") == 1
    assert (provider.asked, site.sent) == ([], [])
    assert f"FAIL  {YES_OR_NO}{NOT_ENOUGH}" in capsys.readouterr().out


@pytest.mark.parametrize(("extra", "asked"), [(0, 1), (0.00001, 0)])
def test_the_least_money_that_is_enough(run, provider, monkeypatch, extra, asked):
    monkeypatch.setattr(ensemble, "write_prompt", lambda *_: "x" * 2500)
    site, bot = run()
    leave(site, cost(dollars=0.56 + extra))  # 0.18 for the answer and 0.01 to read
    bot("--publish")
    assert len(provider.asked) == 9 + asked


def test_a_failure_that_cost_nothing_leaves_all_the_money(run, provider):
    site, bot = run()
    for name in ("one", "two", "three"):
        provider.next[f"maker/{name}"] = [refuses(400)]
    assert bot("--publish") == 1
    assert bot("--publish") == 0
    assert noted(site) == [(0.75, False), (0.0, True), (0.75, False), (0.03, True)]


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_a_run_that_breaks_after_paying_spent_everything(
    run, provider, monkeypatch, capsys, error
):
    site, bot = run()
    with monkeypatch.context() as patch:

        def break_down(*_):
            raise error

        patch.setattr(ensemble, "read_answer", break_down)
        if error is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                bot("--publish")
        else:
            bot("--publish")
            assert "failed while making the forecast" in capsys.readouterr().out
    assert noted(site) == [(0.75, False)]
    provider.asked.clear()
    bot("--publish")
    assert noted(site) == [(0.75, False)]
    assert f"FAIL  {YES_OR_NO}{NOT_ENOUGH}" in capsys.readouterr().out


def test_an_invalid_forecast_is_noted_with_its_cost(run, monkeypatch):
    site, bot = run([post(2, "binary")])
    monkeypatch.setattr("red_bot.runner.problems", lambda *_: ["bad"])
    assert bot("--publish") == 1
    assert site.paths() == [NOTE, NOTE]
    assert noted(site) == [(0.75, False), (0.03, True)]


def test_a_question_has_a_limit_of_tries(run, provider, capsys):
    site, bot = run([post(2, "binary")])
    for name in ("one", "two", "three"):
        provider.next[f"maker/{name}"] = [refuses(400)] * (MOST_TRIES + 1)
    for _ in range(MOST_TRIES):
        bot("--publish")
    assert len(provider.asked) == 3 * MOST_TRIES
    assert TRIED not in capsys.readouterr().out
    site.sent.clear()
    bot("--publish")
    assert len(provider.asked) == 3 * MOST_TRIES
    assert site.sent == []
    assert f"FAIL  {YES_OR_NO}{TRIED}" in capsys.readouterr().out


def test_repeat_also_stays_under_the_limit(run, provider, capsys):
    site, bot = run()
    bot("--publish")
    leave(site, cost("earlier", 0.6))
    assert bot("--publish", "--repeat") == 1
    assert noted(site)[-1] == (0.6, True)  # 0.12 left, so nothing new
    assert f"FAIL  {YES_OR_NO}{NOT_ENOUGH}" in capsys.readouterr().out
    assert noted(site, 1)[2:] == [(0.72, False), (0.03, True)]


def test_the_notes_of_the_same_post_but_another_question_do_not_count(run, provider):
    grouped = group(9, post(11, "binary"), post(12, "binary"))
    site, bot = run([grouped, *OTHERS])
    leave(site, kept(question=5011), number=9)
    assert bot("--publish", "--per-type", "2") == 1
    assert site.question(5011)["my_forecasts"]["latest"] is None
    assert site.question(5012)["my_forecasts"]["latest"]


def test_notes_count_when_they_are_public_or_old(run, provider):
    site, bot = run()
    leave(site, kept(), private=False)
    leave(site, kept(question=5001), number=1)
    for _ in range(45):  # more than two pages
        leave(site, "An older test.", number=1)
    assert bot("--publish") == 1
    assert len(provider.asked) == 6
    assert (len(noted(site)), len(noted(site, 1))) == (1, 1)


# ------------------------------------------------------------- when the site fails


def test_a_note_that_the_site_did_not_store_stops_the_payment(run, provider, capsys):
    site, bot = run()
    site.forgets = NOTE
    assert bot("--publish") == 1
    assert (provider.asked, site.comments) == ([], [])
    assert capsys.readouterr().out.count(NOT_STORED) == 4


def test_a_note_that_the_site_refused_stops_the_payment(run, provider, capsys):
    site, bot = run()
    site.refuse[NOTE] = [400]
    assert bot("--publish") == 1
    assert len(provider.asked) == 9
    out = capsys.readouterr().out
    assert f"{YES_OR_NO}failed while setting the money aside: HTTPError 400" in out
    assert noted(site) == [(0.0, True)]  # in case the site kept the first one
    assert bot("--publish") == 0


def test_comments_that_cannot_be_read_stop_the_payment(run, provider, capsys):
    site, bot = run()
    answer = site.get
    site.get = lambda path, query: (
        (500, {}) if path == "comments" else answer(path, query)
    )
    assert bot("--publish") == 1
    assert (provider.asked, site.sent) == ([], [])
    out = capsys.readouterr().out
    assert out.count("failed while setting the money aside: HTTPError 500") == 4
    site.get = answer
    leave(site, kept().replace("spending 1", "spending 2"))
    assert bot("--publish") == 1
    assert len(provider.asked) == 9


@pytest.mark.parametrize("failures", [1, 2])
def test_a_short_failure_does_not_stop_the_question(run, provider, failures):
    site, bot = run()
    answer, left = site.get, [503] * failures

    def get(path, query):
        return (left.pop(), {}) if path == "comments" and left else answer(path, query)

    site.get = get
    assert bot("--publish") == 0
    assert left == []
    assert len(provider.asked) == 12


def test_a_note_that_arrives_twice_counts_once(run, provider):
    """The site keeps it, but the answer gets lost and the library sends it again."""
    site, bot = run()
    answer, lost = site.post, []

    def post_and_lose(path, body):
        status, reply = answer(path, body)
        if path == COMMENT and body["text"].startswith(NOTE):
            lost.append(path)
            return (status, reply) if len(lost) % 2 == 0 else (500, {})
        return status, reply

    site.post = post_and_lose
    assert bot("--publish") == 0
    assert noted(site) == [(0.75, False)] * 2 + [(0.03, True)] * 2
    assert bot("--publish", "--repeat") == 0
    assert noted(site)[4] == (0.72, False)


def test_a_cost_that_is_not_noted_leaves_a_line_in_the_log(run, provider, capsys):
    site, bot = run()
    site.refuse[NOTE] = [0, 400]
    assert bot("--publish") == 0
    out = capsys.readouterr().out
    assert "note  the cost of post 2 was not noted: HTTPError 400" in out
    assert "published: 4 of 4" in out
    assert noted(site) == [(0.75, False)]


# ---------------------------------------------------------- two runs at the same time


def test_two_runs_do_not_pay_for_the_same_question(run, provider, capsys):
    """Another run notes its money right after this one does."""
    site, bot = run()
    answer = site.post

    def post_too(path, body):
        reply = answer(path, body)
        if path == COMMENT and len(site.notes()) == 1:
            leave(site, kept("other"))
        return reply

    site.post = post_too
    assert bot("--publish") == 1
    assert len(provider.asked) == 9
    assert noted(site) == [(0.75, False), (0.75, False), (0.0, True)]
    assert f"FAIL  {YES_OR_NO}{TAKEN}" in capsys.readouterr().out


@pytest.mark.parametrize("repeat", [False, True])
def test_a_forecast_that_another_run_made_meanwhile_is_kept(
    run, provider, capsys, repeat
):
    """This run read the list of questions before the other one finished."""
    site, bot = run()
    answer = site.get

    def get(path, query):
        if path == "comments" and not site.comments:
            store(site.question(5002), {"probability_yes": 0.6})
            leave(site, kept("other"))
            leave(site, cost("other", 0.03))
            leave(site, "The explanation of the other run.")
        return answer(path, query)

    site.get = get
    arguments = ["--publish", *(["--repeat"] if repeat else [])]
    assert bot(*arguments) == (0 if repeat else 1)
    assert len(provider.asked) == (12 if repeat else 9)
    assert (TAKEN in capsys.readouterr().out) is not repeat
    assert len(noted(site)) == (4 if repeat else 2)
    assert len(site.question(5002)["my_forecasts"]["history"]) == (2 if repeat else 1)


# ------------------------------------------------- notes and the forecast's comment


def test_a_lost_comment_is_repaired_although_there_are_notes(run, provider, capsys):
    site, bot = run()
    bot("--publish")
    site.comments = site.notes()
    provider.asked.clear()
    site.sent.clear()
    assert bot("--publish") == 0
    assert provider.asked == []
    assert site.paths() == [COMMENT] * 4
    assert all("was lost" in c["text"] for c in site.explanations())
    assert capsys.readouterr().out.count("comment repaired and confirmed") == 4


def test_a_note_does_not_confirm_a_comment(run, capsys):
    site, bot = run()
    site.forgets = COMMENT
    assert bot("--publish") == 1
    assert capsys.readouterr().out.count("the site did not store the comment") == 4
    assert site.paths().count(COMMENT) == 8  # each one got its second try
    assert site.paths().count(FORECAST) == 4
