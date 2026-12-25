"""Turns a web page, a CSV or a JSON file into plain text and tables.

It keeps what a person would see, in order. It leaves out menus, scripts and anything
that the page hides, because hidden text is noise at best, and at worst an order meant
for an AI model.
"""

import csv
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from io import StringIO

from red_bot.web import Page

MOST_CELLS = 200_000  # in one table
WIDEST_SPAN = 50  # columns or rows that one cell can cover

SKIPPED = frozenset(
    "script style noscript template svg canvas iframe object nav footer select "
    "button option datalist dialog sup".split()
)
# Elements that start a new line of text.
LINES = frozenset(
    "address article aside blockquote body br caption center dd details div dl dt "
    "fieldset figcaption figure form h1 h2 h3 h4 h5 h6 header hr html li main ol p pre "
    "section summary title ul".split()
)
HEADINGS = frozenset("h1 h2 h3 h4 h5 h6 caption figcaption".split())
EMPTY = frozenset("area base br col embed hr img input link meta source wbr".split())

NUMBER = re.compile(r"[-+−]?[$€£¥]?[\d.,]*\d%?")
# They say nothing about what a text is about.
COMMON = frozenset(
    "a about according after all an and any are as at be been by can data date day do "
    "does each end for from had has have how if in into is it its latest many may month "
    "more most much new no not number of on one only or other our per report reported "
    "result see since than that the their them there these they this time to total up "
    "update us use value was were what when where which who will with would year you "
    "your".split()
)


@dataclass(frozen=True)
class Table:
    rows: tuple[tuple[str, ...], ...]  # every row has the same number of cells
    title: str = ""  # its caption or the heading before it
    header: int = 0  # how many of the first rows are only names

    def names(self) -> list[str]:
        """The name of each column. If the header has several rows, it joins them."""
        columns = zip(*self.rows[: self.header]) if self.header else ()
        found = [" ".join(dict.fromkeys(filter(None, column))) for column in columns]
        return found or [""] * len(self.rows[0])


@dataclass(frozen=True)
class Document:
    title: str = ""
    blocks: tuple[str | Table, ...] = ()

    def tables(self) -> list[Table]:
        return [block for block in self.blocks if isinstance(block, Table)]


def words(text: str) -> set[str]:
    """The words that say what a text is about, without capital letters or plurals."""
    found = set(re.findall(r"[^\W_]{2,}", text.lower())) - COMMON
    return {re.sub(r"(?<=\w\w[^\Ws])s$", "", word) for word in found} - COMMON


def read(page: Page) -> Document:
    if page.kind in ("application/json", "text/json"):
        return _from_json(page.text)
    if "html" in page.kind or re.match(
        r"\s*<(!doctype|html)", page.text, re.IGNORECASE
    ):
        return _from_html(page.text)
    if page.kind != "text/plain" or _looks_like_csv(page.text):
        table = _from_csv(page.text)
        return Document(blocks=(table,) if table else ())
    lines = [" ".join(line.split()) for line in page.text.splitlines()]
    return Document(blocks=tuple(filter(None, lines)))


# ------------------------------------------------------------------------------ HTML


@dataclass
class _Grid:
    """A table while its cells arrive."""

    title: str
    rows: list[list[tuple[str, int, int, bool]]] = field(default_factory=list)
    cell: list[str] | None = None  # the text of the open cell
    shape: tuple[int, int, bool] = (1, 1, False)  # its columns, its rows, is it a name?
    nested: bool = False


class _Reader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.blocks: list[str | Table] = []
        self._line: list[str] = []
        self._heading = ""  # the last one, which names the next table
        self._inside: list[str] = []  # open headings and titles
        self._skip: list[str] = []  # the hidden element, and others like it inside
        self._grids: list[_Grid] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skip:
            if tag == self._skip[0]:
                self._skip.append(tag)
            return
        # The names of the columns are buttons in a table that people can sort.
        skipped = tag in SKIPPED and not (tag == "button" and self._grids)
        if skipped or (tag not in EMPTY and _hidden(dict(attrs))):
            self._skip.append(tag)
            return
        if tag == "table":
            self._end_line()
            if self._grids:
                self._grids[-1].nested = True
            self._grids.append(_Grid(self._heading))
        elif tag in ("tr", "td", "th") and self._grids:
            self._end_cell()
            grid = self._grids[-1]
            if tag == "tr" or not grid.rows:
                grid.rows.append([])
            if tag != "tr":
                sizes = dict(attrs)
                grid.cell = []
                grid.shape = (
                    _span(sizes, "colspan"),
                    _span(sizes, "rowspan"),
                    tag == "th",
                )
        elif tag in LINES:
            self._end_line()
            if tag in HEADINGS or tag == "title":
                self._inside.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self._skip:
            if tag == self._skip[0]:
                self._skip.pop()
            return
        if tag == "table" and self._grids:
            self._end_cell()
            self._end_table(self._grids.pop())
        elif tag in ("tr", "td", "th") and self._grids:
            self._end_cell()
        elif tag in LINES:
            self._end_line()
            if tag in self._inside:
                self._inside.remove(tag)

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        grid = self._grids[-1] if self._grids else None
        if grid is None or (grid.cell is None and "caption" in self._inside):
            self._line.append(data)
        elif grid.cell is not None:
            grid.cell.append(data)

    def close(self) -> None:
        super().close()
        self._end_line()
        while self._grids:  # a page that was never closed
            self._end_cell()
            self._end_table(self._grids.pop())

    def _end_line(self) -> None:
        if self._grids and self._grids[-1].cell is not None:
            self._grids[-1].cell.append(" ")
            return
        text = " ".join("".join(self._line).split())
        self._line.clear()
        if not text:
            return
        if "title" in self._inside:
            self.title = self.title or text
            return
        if "caption" in self._inside and self._grids:
            self._grids[-1].title = text
            return
        if self._inside:
            self._heading = text
        self.blocks.append(text)

    def _end_cell(self) -> None:
        grid = self._grids[-1]
        if grid.cell is not None:
            text = " ".join("".join(grid.cell).split())
            grid.rows[-1].append((text, *grid.shape))
            grid.cell = None

    def _end_table(self, grid: _Grid) -> None:
        rows, header = _fill(grid.rows)
        if (
            len(rows) < 2 or len(rows[0]) < 2 or grid.nested
        ):  # only used to place things
            texts = [" ".join(filter(None, dict.fromkeys(row))) for row in rows]
            found = [text for text in texts if text]
            if self._grids and self._grids[-1].cell is not None:
                self._grids[-1].cell.append(" " + " ".join(found) + " ")
            else:
                self.blocks.extend(found)
            return
        self.blocks.append(Table(rows, grid.title, header))


def _from_html(text: str) -> Document:
    reader = _Reader()
    reader.feed(text)
    reader.close()
    return Document(reader.title, tuple(reader.blocks))


def _hidden(attrs: dict[str, str | None]) -> bool:
    """Whether people do not see an element, or it is only a menu."""
    style = re.sub(r"\s", "", attrs.get("style") or "").lower()
    return (
        "hidden" in attrs
        or attrs.get("role") in ("navigation", "menu", "menubar", "search")
        or attrs.get("aria-hidden") == "true"
        or "display:none" in style
        or "visibility:hidden" in style
    )


def _span(attrs: dict[str, str | None], name: str) -> int:
    said = attrs.get(name) or ""
    return min(max(int(said), 1), WIDEST_SPAN) if said.isdecimal() else 1


def _fill(rows: list[list[tuple[str, int, int, bool]]]) -> tuple[tuple, int]:
    """The rows with the same number of cells, and how many of them are names. A cell
    that covers several places is repeated in each one."""
    filled: list[list[str]] = []
    covered: dict[int, tuple[str, int]] = {}  # column → text and rows that it still has
    header, only_names = 0, True
    for row in rows:
        cells: list[str] = []
        coming = list(row)
        while coming or any(column >= len(cells) for column in covered):
            column = len(cells)
            if column in covered:
                text, left = covered.pop(column)
                if left > 1:
                    covered[column] = (text, left - 1)
                cells.append(text)
            elif coming:
                text, wide, tall, _ = coming.pop(0)
                for place in range(column, column + wide):
                    if tall > 1:
                        covered[place] = (text, tall - 1)
                    cells.append(text)
            else:
                cells.append("")
        if not any(cells):
            continue
        only_names = only_names and bool(row) and all(name for *_, name in row)
        header += only_names
        filled.append(cells)
        if len(filled) * len(cells) > MOST_CELLS:
            break
    width = max(map(len, filled), default=0)
    whole = tuple(tuple(row + [""] * (width - len(row))) for row in filled)
    if not header and _starts_with_names(whole):
        header = 1
    return whole, min(header, max(len(whole) - 1, 0))


def _starts_with_names(rows: tuple[tuple[str, ...], ...]) -> bool:
    """Whether the first row has the names of the columns, although nothing marks it."""
    first, rest = rows[:1], rows[1:4]
    return any(map(_has_numbers, rest)) and not any(map(_has_numbers, first))


def _has_numbers(row: tuple[str, ...]) -> bool:
    return any(NUMBER.fullmatch(cell) for cell in row)


# ------------------------------------------------------------------------------- CSV


def _looks_like_csv(text: str) -> bool:
    lines = [line for line in text.splitlines()[:30] if line.strip()]
    return len(lines) > 2 and any(
        len({line.count(mark) for line in lines[-10:]}) == 1 and lines[-1].count(mark)
        for mark in ",;\t|"
    )


def _from_csv(text: str) -> Table | None:
    """The table of a CSV. Notes before or after it have another number of cells."""
    lines = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    marks = {mark: sum(line.count(mark) for line in lines[:200]) for mark in ",;\t|"}
    mark = max(marks, key=marks.get)
    if not marks[mark]:
        return None
    try:
        rows = list(csv.reader(StringIO("\n".join(lines)), delimiter=mark))
    except csv.Error:  # a cell that never ends
        return None
    widths = [len(row) for row in rows]
    width = max(set(widths), key=widths.count)
    cells = [
        tuple(" ".join(c.split()) for c in row) for row in rows if len(row) == width
    ]
    cells = cells[: MOST_CELLS // max(width, 1)]
    if width < 2 or len(cells) < 2:
        return None
    return Table(tuple(cells), header=int(not _has_numbers(cells[0])))


# ------------------------------------------------------------------------------ JSON


def _from_json(text: str) -> Document:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return Document()
    return Document(blocks=tuple(_tables_in(data, "", 0)))


def _tables_in(data, name: str, depth: int) -> Iterator[Table]:
    """Every list of records, every list of pairs and every set of parallel lists."""
    if depth > 12:
        return
    if isinstance(data, dict):
        lists = {
            key: value
            for key, value in data.items()
            if isinstance(value, list) and value and not any(map(_holds, value))
        }
        for size in dict.fromkeys(map(len, lists.values())):
            same = {key: value for key, value in lists.items() if len(value) == size}
            if len(same) > 1 and size > 1:
                yield _table([tuple(same), *zip(*same.values())], name)
        for key, value in data.items():
            yield from _tables_in(value, str(key), depth + 1)
    elif isinstance(data, list) and data:
        if all(isinstance(item, dict) for item in data):
            keys = [key for key, value in data[0].items() if not _holds(value)]
            if len(keys) > 1 and len(data) > 1:
                yield _table(
                    [tuple(keys), *(tuple(map(i.get, keys)) for i in data)], name
                )
        elif all(isinstance(item, list) and len(item) == len(data[0]) for item in data):
            if len(data[0]) > 1 and len(data) > 1 and not any(map(_holds, data[0])):
                yield _table([("",) * len(data[0]), *map(tuple, data)], name)
                return
        for item in data[:1000]:
            yield from _tables_in(item, name, depth + 1)


def _holds(value) -> bool:
    return isinstance(value, (dict, list))


def _table(rows: list[tuple], name: str) -> Table:
    cells = [
        tuple("" if c is None else " ".join(str(c).split()) for c in row)
        for row in rows
    ]
    return Table(tuple(cells[: MOST_CELLS // len(rows[0])]), name, header=1)
