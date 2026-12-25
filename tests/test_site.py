"""What the bot reads from the site: open questions, and its own comments."""

import pytest
import requests
from fake_site import ME, TOKEN, FakeSite, group, post, store

from red_bot.rules import TEST_AREA
from red_bot.site import PAGE, Site
from red_bot.spending import Spending, write


def read(site: FakeSite) -> list[int]:
    """The numbers of the questions that the bot finds, in the order it finds them."""
    questions = Site(TOKEN, site.url, 0).open_questions(TEST_AREA)
    return [question.id_of_question - 5000 for question in questions]


def many(count: int) -> list[dict]:
    return [post(number, "binary") for number in range(1, count + 1)]


@pytest.mark.parametrize("count", [0, 1, 99, 100, 101, 200, 250])
def test_finds_every_open_question_once(start, count):
    site, _ = start(many(count))
    assert read(site) == list(range(count, 0, -1))


def test_leaves_out_questions_that_are_not_open(start):
    posts = many(5)
    for number, status in ((2, "closed"), (3, "resolved"), (4, "upcoming")):
        posts[number - 1]["status"] = posts[number - 1]["question"]["status"] = status
    site, _ = start(posts)
    assert read(site) == [5, 1]


def test_shorter_pages_leave_no_gap(start):
    site, _ = start(many(90), page=40)
    assert read(site) == list(range(90, 0, -1))


def test_a_question_that_cannot_be_read_leaves_no_gap(start):
    posts = many(250)
    broken = {1, 51, 100, 151, 250}  # some of them at the edges of the pages
    for number in broken:
        del posts[number - 1]["question"]["title"]
    site, _ = start(posts)
    assert sorted(read(site)) == sorted(set(range(1, 251)) - broken)


def test_a_group_counts_as_one_post(start):
    inside = [post(number, "binary") for number in range(1000, 1120)]
    site, _ = start([*many(150), group(999, *inside)])
    assert sorted(read(site)) == [*range(1, 151), *range(1000, 1120)]


def test_a_question_that_opens_while_reading_counts_once(start):
    site, _ = start(many(150))
    answer = site.get

    def get(path, query):
        page = answer(path, query)
        new = 1000 + len(site.posts)
        site.posts[new] = post(new, "binary")  # moves every other one down a place
        return page

    site.get = get
    found = read(site)
    assert len(found) == len(set(found))
    assert set(found) >= set(range(1, 151))


def test_a_site_that_repeats_a_page_does_not_trap_the_run(start):
    site, _ = start(many(150))
    answer = site.get
    site.get = lambda path, query: answer(path, {**query, "offset": ["0"]})
    assert read(site) == list(range(150, 50, -1))


def test_a_failure_on_a_later_page_keeps_the_earlier_ones(start):
    site, _ = start(many(150))
    answer = site.get
    site.get = lambda path, query: (
        answer(path, query) if query["offset"] == ["0"] else (500, {})
    )
    assert read(site) == list(range(150, 50, -1))


def test_a_failure_on_the_first_page_is_an_error(start):
    site, _ = start(many(150))
    site.get = lambda path, query: (500, {})
    with pytest.raises(requests.HTTPError):
        read(site)


# ----------------------------------------------------------------- my own comments


def leave(site: FakeSite, *texts: str, private=True, number=1) -> None:
    """Comments that the bot wrote before, from the oldest to the newest."""
    for text in texts:
        order = {"id": len(site.comments) + 1, "on_post": number}
        site.comments.append({"text": text, "is_private": private, **order})


@pytest.mark.parametrize("private", [0, 1, PAGE - 1, PAGE, PAGE + 1, 3 * PAGE])
@pytest.mark.parametrize("public", [0, 1, PAGE + 1])
def test_reads_every_comment_the_private_ones_first(start, private, public):
    site, _ = start(many(1))
    leave(site, *(f"a{n}" for n in range(private)))
    leave(site, *(f"b{n}" for n in range(public)), private=False)
    leave(site, "on another post", number=2)
    expected = [f"a{n}" for n in reversed(range(private))]
    expected += [f"b{n}" for n in reversed(range(public))]
    assert list(Site(TOKEN, site.url, 0).my_comments(1)) == expected


def test_asks_the_site_only_for_what_it_needs(start):
    site, _ = start(many(1))
    asked, answer = [], site.get

    def get(path, query):
        asked.append((path, query))
        return answer(path, query)

    site.get = get
    leave(site, "new", "newer")
    here = Site(TOKEN, site.url, 0)
    assert here.has_my_comment(1)
    wanted = {"post": ["1"], "author": [str(ME)], "limit": [str(PAGE)]}
    wanted |= {"is_private": ["true"], "offset": ["0"]}
    assert asked == [("users/me", {}), ("comments", wanted)]
    asked.clear()
    assert len(list(here.my_comments(1))) == 2
    assert [query["is_private"] for _, query in asked] == [["true"], ["false"]]
    assert PAGE <= 100  # with more, the site gives 100, and the bot would stop there


def test_a_site_that_repeats_a_page_of_comments_does_not_trap_the_run(start):
    site, _ = start(many(1))
    leave(site, *(f"a{n}" for n in range(3 * PAGE)))
    answer = site.get
    site.get = lambda path, query: answer(path, {**query, "offset": ["0"]})
    assert len(list(Site(TOKEN, site.url, 0).my_comments(1))) == PAGE


@pytest.mark.parametrize("private", [True, False])
def test_a_note_is_not_the_comment_of_a_forecast(start, private):
    site, _ = start(many(1))
    here = Site(TOKEN, site.url, 0)
    note = write(Spending(5001, "a", 0.75, done=False))
    leave(site, *[note] * (PAGE + 1), private=private)
    assert not here.has_my_comment(1)
    leave(site, f"This quotes a note: {note}", private=private)
    leave(site, *[note] * (PAGE + 1), private=private)
    assert here.has_my_comment(1)


def test_reads_the_forecast_that_the_site_has_now(start):
    site, _ = start([group(9, post(11, "binary"), post(12, "binary"))])
    here = Site(TOKEN, site.url, 0)
    first, second = here.open_questions(TEST_AREA)
    assert here.my_forecast(first) is None
    store(site.question(5012), {"probability_yes": 0.7})
    assert here.my_forecast(first) is None
    assert here.my_forecast(second) == pytest.approx([0.3, 0.7])


def test_a_question_that_is_gone_is_an_error(start):
    site, _ = start([group(9, post(11, "binary"), post(12, "binary"))])
    here = Site(TOKEN, site.url, 0)
    first, _ = here.open_questions(TEST_AREA)
    site.posts = {9: group(9, post(12, "binary"), post(13, "binary"))}
    with pytest.raises(ValueError):
        here.my_forecast(first)
