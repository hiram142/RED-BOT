"""The two rounds of news: how the bot searches, what the models read and what it costs."""

import json
from dataclasses import replace
from datetime import date
from functools import partial

import pytest
from conftest import NAMES
from fake_models import KEY, THOUGHTS, refuses, says
from fake_news import KEY as NEWS_KEY
from fake_news import article, finds
from fake_news import refuses as no_news
from fake_site import COMMENT, FORECAST, NOTE, TOKEN, post
from forecasting_tools.data_models.data_organizer import DataOrganizer

from red_bot import ensemble, news
from red_bot.asknews import LONGEST_LINK, Article, AskNews
from red_bot.models import CUT, NO_MONEY, Model
from red_bot.news import LEAST_NEWS, MOST_FOR_GUIDE, MOST_NEWS, NO_ROOM, digest
from red_bot.prompts import NO_WORDS
from red_bot.record import read
from red_bot.research import MOST_PAGES, READ, Study
from red_bot.rules import MOST_PER_QUESTION
from red_bot.spending import MARK

WORDS = "Smith committee vote schedule"


def question(kind="binary", **extra):
    return DataOrganizer.get_question_from_post_json(post(1, kind, **extra))


def chooses(words=WORDS) -> str:
    return f"{THOUGHTS}\n\nSEARCH: {json.dumps({'words': words})}"


@pytest.fixture
def guide(provider) -> Model:
    return Model(
        "guide", "maker/guide", provider.url, "FAKE_KEY", 2, 10, {"low": True}, 2000
    )


@pytest.fixture
def forecast(three, guide, provider, newsroom, monkeypatch):
    """The bot's forecast with news, after the guide says something."""
    monkeypatch.setattr("red_bot.models.time.sleep", lambda _: None)

    def make(said=None, given=None, found=None, dollars=MOST_PER_QUESTION, **more):
        reply = says(chooses()) if said is None else said
        provider.next[guide.model] = [reply] if callable(reply) else reply
        service = AskNews(NEWS_KEY, newsroom.url, pace=0)
        search = partial(news.look, service=service, guide=more.pop("guide", guide))
        read = lambda _: found or Study()  # noqa: E731
        given, models = given or question(), more.pop("models", three)
        return ensemble.forecast(given, models, dollars, read, search)

    return make


def prompt_of(provider, name: str) -> str:
    """What a model was asked, in its last call."""
    asked = [body for body in provider.asked if body["model"] == f"maker/{name}"]
    return asked[-1]["messages"][0]["content"]


# --------------------------------------------------------------------- the two rounds


def test_the_guide_chooses_the_second_search(forecast, provider, newsroom):
    made = forecast()
    assert newsroom.words() == [question().question_text, WORDS]
    assert [asked["hours_back"] for asked in newsroom.asked] == ["48", "3600"]
    assert provider.calls()[0] == "maker/guide"
    assert sorted(provider.calls()[1:]) == sorted(f"maker/{name}" for name in NAMES)
    assert made.payload == pytest.approx(0.7)


def test_the_guide_reads_what_there_is(forecast, provider, newsroom):
    forecast(found=Study("> A page."))
    prompt = prompt_of(provider, "guide")
    for expected in ("Question 1", "Criteria", "> A page.", "Title 2", "Title 3"):
        assert expected in prompt
    assert "SEARCH: " in prompt and "FORECAST" not in prompt
    (asked, *_) = provider.asked
    assert asked["max_tokens"] == 2000 and asked["low"] is True


def test_the_models_read_the_articles_of_both_searches(forecast, provider):
    forecast(found=Study("> A page."))
    for name in NAMES:
        prompt = prompt_of(provider, name)
        assert "> A page." in prompt and "# What the news says" in prompt
        shown = [line for line in prompt.splitlines() if line.startswith("> 2026")]
        assert shown == [
            "> 2026-12-25 | The Example | Title 2",
            "> 2026-12-25 | The Example | Title 4",
            "> 2026-11-30 | The Example | Title 3",
            "> 2026-11-30 | The Example | Title 5",
        ]
        assert prompt.index("the news says") < prompt.index("# Your task")


def test_the_title_has_the_option_of_a_group(forecast, newsroom):
    given = question()
    given.group_question_option = "March"
    forecast(given=given)
    assert newsroom.words()[0] == f"{given.question_text} (March)"


@pytest.mark.parametrize(
    "said, problem",
    [
        (says("half", "length"), CUT),
        (says("I do not know."), NO_WORDS),
        (says(chooses("...")), NO_WORDS),
        (refuses(400), "the provider refused with error 400"),
    ],
)
def test_without_the_words_of_the_guide_it_uses_the_title(
    forecast, newsroom, said, problem
):
    made = forecast(said)
    assert newsroom.words() == [question().question_text] * 2
    assert made.notes[0].startswith(f"guide: {problem}, ")
    assert "with the title again." in made.comment and WORDS not in made.comment
    assert made.payload == pytest.approx(0.7)


def test_a_file_without_a_guide(forecast, provider, newsroom):
    made = forecast(guide=None)
    assert newsroom.words() == [question().question_text] * 2
    assert "maker/guide" not in provider.calls()
    assert made.cost == pytest.approx(0.03)


# -------------------------------------------------------------------------- failures


def test_if_the_first_search_fails_nobody_pays_the_guide(forecast, provider, newsroom):
    newsroom.next = [no_news(402)]
    made = forecast()
    assert len(newsroom.asked) == 1 and "maker/guide" not in provider.calls()
    assert made.notes[0] == "news: AskNews refused with error 402"
    assert (made.payload, made.cost) == pytest.approx((0.7, 0.03))
    assert "the news says" not in prompt_of(provider, "one")
    assert "looked for news" not in made.comment


def test_if_the_second_search_fails_the_first_one_counts(forecast, provider, newsroom):
    newsroom.next = [finds(article(1)), no_news(402)]
    made = forecast()
    assert made.notes[1:3] == (
        "news: the second search failed, AskNews refused with error 402",
        "news: 1 recent and 0 older articles, 1 shown, 1 credits",
    )
    assert "Title 1" in prompt_of(provider, "one")
    assert "five months" not in made.comment and WORDS not in made.comment


def test_an_unexpected_error_does_not_stop_the_forecast(forecast, monkeypatch):
    def breaks(*_):
        raise KeyError("private text")

    monkeypatch.setattr(AskNews, "search", breaks)
    made = forecast()
    assert made.notes[0] == "news: the bot could not understand it, KeyError"
    assert made.payload == pytest.approx(0.7)


@pytest.mark.parametrize("fails", [False, True])
def test_when_nothing_was_found(forecast, provider, newsroom, fails):
    newsroom.next = [finds(), no_news(402) if fails else finds()]
    made = forecast()
    # If one search failed, nobody knows whether there were any.
    said = "found nothing about this question" in prompt_of(provider, "one")
    assert said is not fails
    assert "The models read these articles" not in made.comment


def test_when_no_article_fits(forecast, provider, monkeypatch):
    monkeypatch.setattr(news, "MOST_NEWS", 10)
    monkeypatch.setattr(news, "MOST_FOR_GUIDE", 10)
    made = forecast()
    for name in ("guide", "one"):
        assert "the news says" not in prompt_of(provider, name)
    assert "news: 2 recent and 2 older articles, 0 shown, 6 credits" in made.notes


def test_the_guide_knows_that_the_first_search_found_nothing(
    forecast, provider, newsroom
):
    newsroom.next = [finds()]
    forecast()
    assert "found nothing about this question" in prompt_of(provider, "guide")


# ----------------------------------------------------------------------------- money


def test_the_cost_includes_the_guide(forecast):
    usage = {"prompt_tokens": 900, "completion_tokens": 300, "cost": 0.0123}
    made = forecast(says(chooses(), usage=usage))
    assert made.notes[0] == "guide: used, 300 tokens, 0.0123 dollars"
    assert made.cost == pytest.approx(0.0123 + 0.03)


def test_the_guide_never_takes_the_money_of_the_models(forecast, provider, three):
    """It fails all the time, and each try can cost what it read."""
    made = forecast([refuses(500)] * 9, found=Study("x" * 8000))
    assert provider.calls().count("maker/guide") == 2  # and it would have three more
    assert len(set(provider.calls())) == 4
    assert not any(NO_MONEY in note for note in made.notes[1:])


def test_the_bot_does_not_wait_long_for_the_guide(forecast, provider, newsroom):
    forecast([refuses(429, Retry_After="130")])
    assert provider.calls().count("maker/guide") == 1
    assert newsroom.words() == [question().question_text] * 2


@pytest.mark.parametrize("size", [0, 3_000, 8_000])
@pytest.mark.parametrize("spent", [0.0, 0.02, 0.05])
def test_the_news_never_leave_a_model_out(forecast, provider, newsroom, size, spent):
    """However long the articles are, the worst cases of the three models still fit."""
    long = [article(n, key_points=["ñ" * 690]) for n in range(10)]
    newsroom.next = [finds(*long[:5]), finds(*long[5:])]
    usage = {"prompt_tokens": 1, "completion_tokens": 1, "cost": spent}
    made = forecast(says(chooses(), usage=usage), found=Study("x" * size))
    assert not any(NO_MONEY in note for note in made.notes)
    prompt = prompt_of(provider, "one")
    worst = 3 * (len(prompt.encode()) * 4 + 9_000 * 20) / 1e6
    assert worst <= MOST_PER_QUESTION - spent
    assert LEAST_NEWS / 2 < prompt.count("ñ") * 2 <= MOST_NEWS


@pytest.mark.parametrize("dollars", [0.25, 0.26, 0.27, 0.28])
@pytest.mark.parametrize("fails", [1, 2, 3])
def test_new_tries_never_go_over_the_limit(forecast, provider, three, dollars, fails):
    """A model fails, and then its answer costs all that it can. The guide paid too."""
    last = says(usage={})  # without the cost, the bot counts the most that it can be
    provider.next["maker/one"] = [*[refuses(500)] * fails, last]
    usage = {"prompt_tokens": 0, "completion_tokens": 2_000, "cost": 0.02}
    said, pages = says(chooses(), usage=usage), Study("x" * 5_000)
    made = forecast(said, found=pages, models=three[:1], dollars=dollars)
    assert made.notes[0] == "guide: used, 2000 tokens, 0.0200 dollars"
    assert 0.02 < made.cost <= dollars


def test_without_room_for_the_news_it_does_not_search(forecast, newsroom, provider):
    made = forecast(dollars=0.57)
    assert newsroom.asked == [] and "maker/guide" not in provider.calls()
    assert made.notes[0] == NO_ROOM
    assert "looked for news" not in made.comment


def test_models_that_cost_nothing(forecast, provider, newsroom, three):
    free = [replace(model, input=0, output=0) for model in three]
    long = [article(n, key_points=["ñ" * 690]) for n in range(10)]
    newsroom.next = [finds(*long[:5]), finds(*long[5:])]
    forecast(models=free)
    assert MOST_NEWS - 1500 < prompt_of(provider, "one").count("ñ") * 2 <= MOST_NEWS


def test_the_agreed_sizes():
    assert (LEAST_NEWS, MOST_FOR_GUIDE, MOST_NEWS) == (2_000, 3_000, 8_000)


# ------------------------------------------------------------------- the text of them


def made_of(number: int, day: int = 1, **extra) -> Article:
    link = f"https://news.example/{number}"
    usual = Article(date(2026, 12, day), "Source", f"Title {number}", "Text.", link)
    return replace(usual, **extra)


def test_the_searches_take_turns():
    first, second = [made_of(1), made_of(2), made_of(3)], [made_of(4)]
    size = len("> 2026-12-01 | Source | Title 1\n> Text.\n>\n")
    _, shown = digest([first, second], 3 * size)
    assert shown == [made_of(1), made_of(4), made_of(2)]


def test_the_newest_ones_go_first():
    old, new = made_of(1, day=2), made_of(2, day=24)
    text, shown = digest([[old], [new]], 1000)
    assert shown == [new, old]
    assert text == (
        "> 2026-12-24 | Source | Title 2\n> Text.\n"
        ">\n"
        "> 2026-12-02 | Source | Title 1\n> Text."
    )


def test_the_same_article_only_goes_once():
    first = made_of(1)
    link = made_of(2, url=first.url)
    title = made_of(3, title="TITLE 1")
    _, shown = digest([[first, made_of(4)], [link, title]], 1000)
    assert shown == [first, made_of(4)]


def test_an_article_that_does_not_fit_leaves_its_place():
    long = made_of(1, text="ñ" * 100)
    text, shown = digest([[long, made_of(2)]], 100)
    assert shown == [made_of(2)] and len(text.encode()) <= 100
    assert digest([[long]], 100) == ("", [])
    assert digest([[], []], 1000) == ("", [])


def test_the_text_is_never_too_long():
    for most in range(200):
        text, shown = digest([[made_of(1, title="ñ"), made_of(2), made_of(3)]], most)
        assert len(text.encode()) <= most and text.count(" | Source | ") == len(shown)
    assert len(shown) == 3


def test_every_line_is_a_quote():
    text, _ = digest([[made_of(n) for n in range(5)]], 1000)
    assert all(line.startswith(">") for line in text.splitlines())


def test_the_guide_gets_a_short_text(forecast, provider, newsroom):
    newsroom.next = [finds(*(article(n, key_points=["ñ" * 690]) for n in range(10)))]
    forecast()
    assert 0 < prompt_of(provider, "guide").count("ñ") * 2 <= MOST_FOR_GUIDE


# ----------------------------------------------------------- the comment and the logs


def test_the_comment_says_how_it_searched(forecast):
    comment = forecast().comment
    assert f'chose: "{WORDS}".' in comment
    for number in (2, 3, 4, 5):
        assert f"\n- <https://news.example/{number}>" in comment
    assert comment.index("looked for news") < comment.index("## one")


def test_the_comment_is_never_too_long(forecast, provider, newsroom):
    """The longest answers, addresses and words at the same time."""

    def many(first: int) -> list[dict]:
        link = "https://news.example/{}/" + "a" * LONGEST_LINK
        return [
            article(n, article_url=link.format(n)[:LONGEST_LINK], key_points=["Text."])
            for n in range(first, first + 10)
        ]

    newsroom.next = [finds(*many(10)), finds(*many(20))]
    page = "https://page.example/{}/" + "a" * 2_000
    pages = tuple((page.format(n)[:2_000], READ) for n in range(MOST_PAGES))
    curve = {"10%": 10, "20%": 20, "40%": 30, "60%": 40, "80%": 50, "90%": 60}
    answer = "x" * 60_000 + f"FORECAST: {json.dumps(curve)}"
    for name in NAMES:
        provider.next[f"maker/{name}"] = [says(answer)]
    given = question("numeric")
    comment = forecast(
        says(chooses("word " * 9_000)), given, Study("> A page.", pages)
    ).comment
    assert comment.count("- <https://news.example/") == 20
    assert comment.count("- <https://page.example/") == MOST_PAGES
    assert len(comment) < 150_000  # the most that the site accepts
    assert read(comment) is not None


def test_the_comment_has_the_words_that_it_looked_for(forecast, newsroom):
    comment = forecast(says(chooses("word " * 9_000))).comment
    assert f'chose: "{newsroom.words()[1]}".' in comment


@pytest.fixture
def bot(start, provider, newsroom, tmp_path, monkeypatch):
    """A site and the whole bot, with three models, a guide and AskNews."""
    monkeypatch.setenv("ASKNEWS_API_KEY", f" {NEWS_KEY}\n")
    monkeypatch.setattr("red_bot.models.time.sleep", lambda _: None)
    entry = 'name = "{0}"\nmodel = "maker/{0}"\nurl = "{1}"\nkey = "{2}"\n'
    entry += "input = 4\noutput = 20\n"
    models = "".join(
        "[[models]]\n" + entry.format(name, provider.url, "FAKE_KEY") for name in NAMES
    )
    file = tmp_path / "models.toml"

    def begin(*arguments, guide_key="FAKE_KEY"):
        last = entry.format("guide", provider.url, guide_key) + "tokens = 2000\n"
        file.write_text(f"{models}[guide]\n{last}")
        site, run = start()
        provider.next["maker/guide"] = [says(chooses()) for _ in range(4)]
        code = run("--models", str(file), *arguments, news_url=newsroom.url)
        return site, code

    return begin


def test_a_whole_run_with_news(bot, provider, newsroom, capfd):
    site, code = bot("--publish")
    assert code == 0
    assert site.paths() == [NOTE, FORECAST, COMMENT, NOTE] * 4
    assert len(newsroom.asked) == 8 and provider.calls().count("maker/guide") == 4
    assert all(WORDS in comment["text"] for comment in site.explanations())
    # The cost that the site keeps has the call to the guide.
    notes = [note["text"].removeprefix(MARK).split("\n")[0] for note in site.notes()]
    assert [json.loads(note)["dollars"] for note in notes] == [0.75, 0.04] * 4
    said = "".join(capfd.readouterr())
    assert "News: AskNews" in said
    assert said.count("news: 2 recent and 2 older articles, 4 shown, 6 credits") == 4
    for private in (NEWS_KEY, KEY, TOKEN, WORDS, "Title", "news.example", THOUGHTS):
        assert private not in said


def test_without_its_key_the_bot_does_not_look_for_news(
    bot, newsroom, provider, monkeypatch, capsys
):
    monkeypatch.setenv("ASKNEWS_API_KEY", " ")
    _, code = bot("--publish")
    assert code == 0 and newsroom.asked == []
    assert "maker/guide" not in provider.calls()
    assert "News: none, because ASKNEWS_API_KEY is not set" in capsys.readouterr().out


def test_the_guide_needs_its_key(bot, newsroom, provider, monkeypatch, capsys):
    monkeypatch.delenv("OTHER_KEY", raising=False)
    site, code = bot("--publish", guide_key="OTHER_KEY")
    assert code == 2 and "OTHER_KEY is not set" in capsys.readouterr().out
    assert site.sent == [] and newsroom.asked == provider.asked == []
