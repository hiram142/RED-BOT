"""Texts of others, before they go in a prompt or in a comment."""

import pytest

from red_bot.quotes import is_link, one_line


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("two words", "two words"),
        ("  two \n\n words\t", "two words"),
        ("a\r\nb\x0bc\x0cd\x1ce\x85f\u2028g\u2029h", "a b c d e f g h"),
        ("a\x00b\x1bc\x7fd", "a b c d"),
        ("sin acentos no, 語 😀", "sin acentos no, 語 😀"),
        ("", ""),
        (None, ""),
        (7, "7"),
    ],
)
def test_a_text_in_one_line(text, expected):
    assert one_line(text, 100) == expected


def test_a_long_text_loses_whole_words():
    assert one_line("one two three", 13) == "one two three"
    assert one_line("one two three four", 15) == "one two [...]"
    assert one_line("one two three four", 15, end="") == "one two three"
    for most in range(6, 60):
        assert len(one_line("word " * 30, most)) <= most


def test_a_long_word_is_cut():
    assert one_line("x" * 30, 12) == "xxxxxx [...]"


@pytest.mark.parametrize(
    "link", ["https://a.example/", "http://a.example/b?c=1&d=(2)#e", "https://á.mx/語"]
)
def test_a_link(link):
    assert is_link(link, 40)
    assert is_link(link, len(link)) and not is_link(link, len(link) - 1)


@pytest.mark.parametrize(
    "link",
    [
        "",
        None,
        5,
        "a.example",
        "ftp://a.example/",
        "javascript:alert(1)",
        "https://",
        "https://a.example/ b",
        "https://a.example/\n> b",
        "https://a.example/>b",
        "https://a.example/<b",
        "https://a.example/\x00",
        " https://a.example/",
    ],
)
def test_what_is_not_a_link(link):
    assert not is_link(link, 100)
