"""What the bot reads from the site: every open question, however many there are."""

import pytest
import requests
from fake_site import TOKEN, FakeSite, group, post

from red_bot.rules import TEST_AREA
from red_bot.site import Site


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
