"""What the bot understands of a page: its text, in order, and its tables."""

import json

import pytest

from red_bot import pages
from red_bot.pages import Document, Table, read, words
from red_bot.web import Page


def html(text: str) -> Document:
    return read(Page("http://example.com/", "text/html", text))


def rows(*lines: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(cell.strip() for cell in line.split("|")) for line in lines)


def row(line: str, tag: str = "td") -> str:
    cells = "".join(f"<{tag}>{cell.strip()}</{tag}>" for cell in line.split("|"))
    return f"<tr>{cells}</tr>"


# ------------------------------------------------------------------------------- text


def test_the_text_of_a_page_in_order():
    found = html(
        "<!doctype html><html><head><title> The\n page </title></head><body>"
        "<h1>Big &amp; bold</h1><p>One <b>two</b>\n three<br>four</p>"
        "<ul><li>five<li>six</ul>seven<div>eight</div></body></html>"
    )
    assert found.title == "The page"
    assert found.blocks == (
        "Big & bold",
        "One two three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
    )


@pytest.mark.parametrize(
    "hidden",
    [
        "<script>bad()</script>",
        "<style>.a {color: red}</style>",
        "<noscript>bad</noscript>",
        "<template><p>bad</p></template>",
        "<svg><title>bad</title><text>bad</text></svg>",
        "<nav><ul><li>bad</li></ul></nav>",
        "<footer>bad</footer>",
        "<button>bad</button>",
        "<select><option>bad<option>bad</select>",
        "<p hidden>bad</p>",
        "<div aria-hidden='true'>bad <div>bad</div> bad</div>",
        "<div role='navigation'>bad</div>",
        "<div style='display : none'>bad<p>bad</p></div>",
        "<span style='color: red; VISIBILITY: hidden'>bad</span>",
        "<!-- bad -->",
        "<p>good<sup>[bad]</sup></p>",
    ],
)
def test_leaves_out_what_people_do_not_see(hidden):
    found = html(f"<p>before</p>{hidden}<p>after</p>")
    text = " ".join(found.blocks)
    assert "bad" not in text
    assert text.startswith("before") and text.endswith("after")


def test_what_is_visible_stays():
    found = html(
        "<div aria-hidden='false'>one</div><div style='display:block'>two</div>"
        "<input hidden><img hidden><p>three</p>"
    )
    assert found.blocks == ("one", "two", "three")


def test_plain_text():
    page = Page("u", "text/plain", "One  line\n\n\tanother\n")
    assert read(page).blocks == ("One line", "another")


def test_a_page_that_says_it_is_plain_text():
    page = Page("u", "text/plain", " <!DOCTYPE html><title>x</title><p>one</p>")
    assert read(page) == Document("x", ("one",))


# ----------------------------------------------------------------------------- tables


def test_a_table_with_its_names():
    found = html(
        f"<h2>Prices</h2><table><thead>{row('Date | Close', 'th')}</thead><tbody>"
        f"{row('May 1 | 1,234.5')}{row('May 2 | <b>7</b> %')}</tbody></table><p>end</p>"
    )
    table = Table(rows("Date | Close", "May 1 | 1,234.5", "May 2 | 7 %"), "Prices", 1)
    assert found.blocks == ("Prices", table, "end")
    assert found.tables() == [table]
    assert table.names() == ["Date", "Close"]


def test_the_caption_names_a_table():
    found = html(
        f"<h2>Prices</h2><table><caption>Of <i>gold</i></caption>{row('a | b', 'th')}"
        f"{row('1 | 2')}</table>"
    )
    assert found.tables()[0].title == "Of gold"


def test_names_that_nothing_marks():
    found = html(f"<table>{row('Day | Price')}{row('May 1 | 5')}</table>")
    assert found.tables()[0].names() == ["Day", "Price"]
    # All these rows can be data.
    for lines in (["May 1 | 5", "May 2 | 6"], ["Spain | big", "Peru | big"]):
        found = html(f"<table>{''.join(map(row, lines))}</table>")
        assert found.tables() == [Table(rows(*lines), "", 0)]
        assert found.tables()[0].names() == ["", ""]


def test_names_in_two_rows():
    head = "<tr><th rowspan=2>Day</th><th colspan=2>Price</th></tr>"
    found = html(
        f"<table>{head}{row('Open | Close', 'th')}{row('May 1 | 5 | 6')}</table>"
    )
    assert found.tables()[0].names() == ["Day", "Price Open", "Price Close"]


def test_names_that_are_buttons():
    head = "<tr><th><button>Day</button></th><th><button>Price</button></th></tr>"
    found = html(f"<table>{head}{row('May 1 | 5')}</table>")
    assert found.tables()[0].names() == ["Day", "Price"]


def test_the_first_cell_of_each_row_can_be_a_name():
    lines = "".join(
        f"<tr><th>{name}</th><td>{n}</td></tr>" for n, name in enumerate("abc")
    )
    assert html(f"<table>{lines}</table>").tables()[0].header == 0


def test_cells_that_cover_several_places():
    found = html(
        f"<table>{row('A | B | C', 'th')}<tr><td rowspan=3>x</td><td colspan=2>1</td>"
        f"</tr>{row('2 | 3')}{row('4 | 5')}{row('y | 6 | 7')}</table>"
    )
    expected = rows("A | B | C", "x | 1 | 1", "x | 2 | 3", "x | 4 | 5", "y | 6 | 7")
    assert found.tables()[0].rows == expected


def test_rows_of_different_sizes():
    found = html(
        f"<table>{row('A | B', 'th')}{row('1')}{row('')}{row('2 | 3 | 4')}</table>"
    )
    assert found.tables()[0].rows == rows("A | B |", "1 | |", "2 | 3 | 4")


def test_tables_without_closing_tags():
    found = html("<table><tr><th>A<th>B<tr><td>1<td>2<tr><td>3<td>4</table>end")
    assert found.blocks == (Table(rows("A | B", "1 | 2", "3 | 4"), "", 1), "end")
    found = html("<table><tr><th>A<th>B<tr><td>1<td>2")
    assert found.tables() == [Table(rows("A | B", "1 | 2"), "", 1)]


def test_a_table_that_only_places_things_is_text():
    inner = f"<table>{row('Day | Price', 'th')}{row('May 1 | 5')}</table>"
    found = html(f"<table><tr><td>Menu</td><td><p>Text</p>{inner}</td></tr></table>")
    assert found.blocks == (Table(rows("Day | Price", "May 1 | 5"), "", 1), "Menu Text")
    assert html("<table><tr><td>one</td></tr></table>").blocks == ("one",)
    # Also if it has several rows and columns.
    outer = f"{row('Menu | Help')}<tr><td>Text</td><td>{inner}</td></tr>"
    found = html(f"<table>{outer}</table>")
    assert len(found.tables()) == 1
    assert found.blocks[1:] == ("Menu Help", "Text")


def test_a_table_can_be_very_long(monkeypatch):
    monkeypatch.setattr(pages, "MOST_CELLS", 100)
    lines = "".join(row(f"{n} | {n}") for n in range(1000))
    assert len(html(f"<table>{lines}</table>").tables()[0].rows) <= 51


@pytest.mark.parametrize("said", ["1000000000", "-5", "x", "", "0", "½"])
def test_cells_that_say_an_odd_size(said):
    found = html(f"<table><tr><td colspan='{said}'>a</td><td>b</td></tr>{row('1 | 2')}")
    first = found.tables()[0].rows[0]
    assert first[0] == "a" and "b" in first
    assert len(first) == (pages.WIDEST_SPAN + 1 if len(said) > 5 else 2)


@pytest.mark.parametrize(
    "piece",
    [
        "<",
        "<a ",
        "</",
        "<!--",
        "<![CDATA[",
        "&",
        "&#",
        "<td>",
        "<table>",
        "<div hidden>",
    ],
)
def test_a_broken_page_is_not_an_error(piece):
    html(piece * 20_000)


# ----------------------------------------------------------------------- CSV and JSON


def csv(text: str, kind: str = "text/csv") -> Document:
    return read(Page("u", kind, text))


@pytest.mark.parametrize("mark", [",", ";", "\t", "|"])
def test_a_csv(mark):
    lines = ["date,price", '2026-01-01,"5"', "2026-01-02,6"]
    found = csv("\ufeff" + "\r\n".join(lines).replace(",", mark))
    table = Table((("date", "price"), ("2026-01-01", "5"), ("2026-01-02", "6")), "", 1)
    assert found.blocks == (table,)


def test_a_csv_without_names():
    assert csv("2026-01-01,5\n2026-01-02,6").tables()[0].header == 0


def test_notes_around_a_csv():
    text = "A title, with a comma, or two\n\ndate,price\n1,2\n3,4\n5,6\nSource: me\n"
    assert csv(text).tables()[0].rows == rows("date | price", "1 | 2", "3 | 4", "5 | 6")


def test_a_csv_that_says_it_is_plain_text():
    text = "date,price\n1,2\n3,4\n"
    assert csv(text, "text/plain").tables()[0].names() == ["date", "price"]


@pytest.mark.parametrize("text", ["", "one", "one\ntwo", "a,b", '"' + "a,b\n" * 40_000])
def test_a_csv_with_nothing(text):
    assert csv(text).blocks == ()


def as_json(data) -> Document:
    return read(Page("u", "application/json", json.dumps(data)))


def test_records_in_json():
    data = {"ok": True, "data": {"prices": [{"day": "a", "value": 1.5}, {"day": "b"}]}}
    table = Table(rows("day | value", "a | 1.5", "b |"), "prices", 1)
    assert as_json(data).tables() == [table]


def test_long_blanks_in_json():
    found = as_json([{"day": " a \n b", "value": " " * 100_000}, {"day": "c"}])
    assert found.tables()[0].rows[1:] == rows("a b |", "c |")


def test_pairs_in_json():
    found = as_json({"prices": [["a", 1], ["b", 2]]})
    assert found.tables() == [Table(rows("|", "a | 1", "b | 2"), "prices", 1)]


def test_parallel_lists_in_json():
    found = as_json({"x": {"day": ["a", "b"], "value": [1, None], "other": [1, 2, 3]}})
    assert found.tables() == [Table(rows("day | value", "a | 1", "b |"), "x", 1)]


@pytest.mark.parametrize(
    "text", ["", "{", "[" * 100_000, "null", "3", '"a"', "[]", "{}"]
)
def test_json_with_nothing(text):
    assert read(Page("u", "application/json", text)).blocks == ()


# ------------------------------------------------------------------------------ words


def test_the_words_of_a_text():
    assert words("How many U.S. CASES will the CDC report in 2026?") == {
        "case",
        "cdc",
        "2026",
    }
    assert words("Adj Close**, 10 Yr (%) class_gas prices") == {
        "adj",
        "close",
        "10",
        "yr",
        "class",
        "gas",
        "price",
    }
    assert words("According to the latest data of the report") == set()
