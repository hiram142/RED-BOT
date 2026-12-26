"""The reader of web pages, against a web where any page can be a trap."""

import gzip
import time
import tracemalloc

import pytest
from fake_web import PUBLIC, drips, gives, moves, never_answers

from red_bot import web
from red_bot.rules import CLOSED_SITES
from red_bot.web import MOST_BYTES, MOST_HOPS, MOST_ROBOTS, Page, Robots, Unread, Web

PAGE = "http://example.com/page"
ROBOTS = "http://example.com/robots.txt"


def problem(url: str, reader: Web | None = None) -> str:
    """Why the bot did not read an address."""
    with pytest.raises(Unread) as error:
        (reader or Web()).read(url)
    return str(error.value)


def rules(*lines: str):
    return gives("\n".join(lines), "text/plain")


# ------------------------------------------------------------------------ a good page


def test_reads_a_page(internet):
    internet.pages[PAGE] = gives("<p>Año</p>", "text/html; charset=utf-8")
    assert Web().read(PAGE) == Page(PAGE, "text/html", "<p>Año</p>")
    assert internet.asked == [ROBOTS, PAGE]


def test_says_who_it_is_and_never_sends_anything_private(internet, monkeypatch):
    for name in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "ASKNEWS_API_KEY"):
        monkeypatch.setenv(name, "private")
    monkeypatch.setenv("HTTP_PROXY", "http://user:private@127.0.0.1:1")
    internet.pages[PAGE] = gives("text", Set_Cookie="visit=private")
    internet.pages["http://example.com/other"] = gives("text")
    reader = Web()
    reader.read(PAGE)
    reader.read("http://example.com/other")
    for headers in internet.headers:
        assert headers.pop("Host") == "example.com"
        assert headers == web.HEADERS
    assert "github.com/hiram142/RED-BOT" in web.HEADERS["User-Agent"]


def test_asks_for_each_page_only_once(internet):
    internet.pages[PAGE] = gives("text")
    reader = Web()
    for url in (PAGE, f"{PAGE}#part", PAGE):
        assert reader.read(url).text == "text"
    for _ in range(2):
        assert problem("http://example.com/none", reader) == web.REFUSED.format(
            status=404
        )
    assert internet.asked == [ROBOTS, PAGE, "http://example.com/none"]


def test_waits_between_two_requests_to_the_same_site(internet, monkeypatch):
    waits = []
    monkeypatch.setattr(web, "PAUSE", 5)
    monkeypatch.setattr(web.time, "sleep", waits.append)
    internet.pages[PAGE] = internet.pages["http://other.com/"] = gives("text")
    reader = Web()
    reader.read(PAGE)
    reader.read("http://other.com/")
    assert [round(wait) for wait in waits] == [0, 5, 0, 5]


# ------------------------------------------------------------------ dangerous addresses


@pytest.mark.parametrize(
    "url",
    [
        "",
        "example.com/page",
        "//example.com/page",
        "ftp://example.com/page",
        "file:///etc/passwd",
        "gopher://example.com/",
        "javascript:alert(1)",
        "http:///page",
        "http://user@example.com/",
        "http://user:word@example.com/",
        "http://@example.com/",
        "http://example.com:8080/",
        "http://example.com:443/",
        "https://example.com:80/",
        "http://example.com:99999/",
        "http://example.com:x/",
        "http://[::1/",
        "http://./",
        "http://ｅｘａｍｐｌｅ.com/",
        "http://finance.yahoo.com\\.example.com/",
        "http://finance%2Eyahoo.com/",
        "http://finance.yahoo.com;.example.com/",
        "http://example.com .other.com/",
    ],
)
def test_only_normal_addresses(internet, url):
    assert problem(url) == web.NOT_WEB
    assert internet.called == []


PRIVATE = [
    "127.0.0.1",
    "127.8.8.8",
    "0.0.0.0",
    "10.1.2.3",
    "172.16.0.1",
    "172.31.255.255",
    "192.168.1.1",
    "169.254.169.254",
    "168.63.129.16",
    "100.64.0.1",
    "192.0.2.1",
    "198.18.0.1",
    "224.0.0.1",
    "255.255.255.255",
    "::",
    "::1",
    "fe80::1",
    "fe80::1%eth0",
    "fc00::1",
    "fd12:3456::1",
    "ff02::1",
    "2001:db8::1",
    "::ffff:127.0.0.1",
    "::ffff:169.254.169.254",
    "::ffff:8.8.8.8",
    "::127.0.0.1",
    "64:ff9b::a9fe:a9fe",
    "64:ff9b::7f00:1",
    "64:ff9b:1::a9fe:a9fe",
    "fec0::1",
    "5f00::1",
    "2002:7f00:1::",
    "2001:0:4136:e378:8000:63bf:80ff:fffe",
]


@pytest.mark.parametrize("number", PRIVATE)
def test_never_connects_to_a_private_address(internet, number):
    internet.pages[PAGE] = gives("a secret")
    internet.numbers["example.com"] = [number]
    assert problem(PAGE) == web.NOT_PUBLIC
    # One private address is enough, wherever it is on the list.
    internet.numbers["example.com"] = [PUBLIC, number]
    assert problem(PAGE) == web.NOT_PUBLIC
    assert internet.called == []


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "169.254.169.254", "[::1]", "2130706433"]
)
def test_never_connects_to_a_private_address_written_as_a_number(internet, host):
    internet.numbers[host.strip("[]")] = ["127.0.0.1"]
    assert problem(f"http://{host}/") == web.NOT_PUBLIC
    assert internet.called == []


def test_connects_to_the_same_address_that_it_checked(internet):
    """A trap can give a public address when the bot checks, and a private one later."""
    internet.pages[PAGE] = gives("text")
    looks = iter([[PUBLIC], ["127.0.0.1"]])
    internet.numbers = {"example.com": None}
    find = internet._find

    def changes(host, port, *_, **__):
        internet.numbers[host] = next(looks)
        return find(host, port)

    web.socket.getaddrinfo = changes
    assert problem(PAGE) == web.NOT_PUBLIC
    assert internet.called == [(PUBLIC, 80)]  # for robots.txt
    assert internet.asked == [ROBOTS]


@pytest.mark.parametrize("place", [0, 1, 2])
def test_tries_every_address_of_a_name(internet, monkeypatch, place):
    internet.pages[PAGE] = gives("text")
    numbers = ["2606:2800:220:1::1", "2606:2800:220:1::2"]
    numbers.insert(place, PUBLIC)
    internet.numbers["example.com"] = numbers
    dial = internet._dial

    def only_old_ones(address, timeout):
        if ":" in address[0]:
            raise OSError("no route")
        return dial(address, timeout)

    monkeypatch.setattr(web, "_dial", only_old_ones)
    assert Web().read(PAGE).text == "text"


def test_a_secure_address_goes_through_the_same_check(internet):
    internet.numbers["private.com"] = ["10.0.0.1"]
    assert problem("https://private.com/") == web.NOT_PUBLIC
    assert problem("https://example.com/") == web.NO_CONNECTION  # it is not secure
    assert internet.called == [(PUBLIC, 443)]


def test_a_name_that_does_not_exist(internet):
    internet.numbers["example.com"] = []
    assert problem(PAGE) == web.NO_ADDRESS


@pytest.mark.parametrize("site", CLOSED_SITES)
def test_never_opens_the_sites_that_the_team_has_not_approved(internet, site):
    for host in (site, f"www.{site}", f"uk.finance.{site}", f"{site}.", site.upper()):
        assert problem(f"https://{host}/page") == web.CLOSED
    assert internet.called == []
    # These only look like them.
    for host in (f"not{site}", f"{site}.example.com"):
        internet.pages[f"http://{host}/"] = gives("text")
        assert Web().read(f"http://{host}/").text == "text"


def test_the_sites_that_are_closed():
    assert set(CLOSED_SITES) == {
        "yahoo.com",
        "stlouisfed.org",
        "kalshi.com",
        "polymarket.com",
        "manifold.markets",
    }


# -------------------------------------------------------------------------- redirects


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_follows_a_redirect_and_checks_the_new_site(internet, status):
    internet.pages[PAGE] = moves("http://other.com/new#part", status)
    internet.pages["http://other.com/new"] = gives("text")
    assert Web().read(PAGE).url == "http://other.com/new"
    assert internet.asked == [
        ROBOTS,
        PAGE,
        "http://other.com/robots.txt",
        "http://other.com/new",
    ]


@pytest.mark.parametrize(
    ("where", "reason"),
    [
        ("http://inside.com/", web.NOT_PUBLIC),
        ("http://169.254.169.254/latest/meta-data/", web.NOT_PUBLIC),
        ("file:///etc/passwd", web.NOT_WEB),
        ("http://example.com:22/", web.NOT_WEB),
        ("https://finance.yahoo.com/quote/X", web.CLOSED),
        ("http://closed.com/", web.ROBOTS),
        ("", web.REFUSED.format(status=302)),
    ],
)
def test_a_redirect_cannot_avoid_the_rules(internet, where, reason):
    internet.numbers |= {"inside.com": ["192.168.0.1"]}
    internet.numbers |= {"169.254.169.254": ["169.254.169.254"]}
    internet.pages["http://closed.com/robots.txt"] = rules(
        "User-agent: *", "Disallow: /"
    )
    internet.pages[PAGE] = moves(where)
    assert problem(PAGE) == reason
    # The same trap in robots.txt.
    internet.pages[ROBOTS] = moves(where)
    if reason != web.ROBOTS:
        assert problem(PAGE) == reason


@pytest.mark.parametrize("status", [201, 300, 304, 305, 306, 401, 403, 404, 503])
def test_an_error_with_another_address_is_not_a_redirect(internet, status):
    internet.pages[PAGE] = moves("http://other.com/", status)
    assert problem(PAGE) == web.REFUSED.format(status=status)
    assert internet.asked == [ROBOTS, PAGE]


def test_relative_redirects(internet):
    internet.pages[PAGE] = moves("../new?a=1")
    internet.pages["http://example.com/new?a=1"] = gives("text")
    assert Web().read(PAGE).url == "http://example.com/new?a=1"


@pytest.mark.parametrize("extra", [0, 1])
def test_the_most_redirects(internet, extra):
    last = MOST_HOPS + extra
    for hop in range(last):
        internet.pages[f"http://example.com/{hop}"] = moves(f"/{hop + 1}")
    internet.pages[f"http://example.com/{last}"] = gives("text")
    if extra:
        assert problem("http://example.com/0") == web.TOO_MANY_HOPS
    else:
        assert Web().read("http://example.com/0").text == "text"


def test_a_redirect_without_end(internet):
    internet.pages[PAGE] = moves(PAGE)
    assert problem(PAGE) == web.TOO_MANY_HOPS
    assert internet.asked.count(PAGE) == MOST_HOPS + 1
    internet.pages[ROBOTS] = moves(ROBOTS)
    assert problem(PAGE) == web.TOO_MANY_HOPS


# ------------------------------------------------------------------------- robots.txt


def test_a_page_that_robots_txt_forbids(internet):
    internet.pages[ROBOTS] = rules("User-agent: *", "Disallow: /page")
    internet.pages[PAGE] = internet.pages["http://example.com/other"] = gives("text")
    reader = Web()
    assert problem(PAGE, reader) == web.ROBOTS
    assert reader.read("http://example.com/other").text == "text"
    assert internet.asked == [ROBOTS, "http://example.com/other"]


@pytest.mark.parametrize("status", [404, 410])
def test_without_robots_txt_there_are_no_rules(internet, status):
    internet.pages[ROBOTS] = gives("Disallow: /", status=status)
    internet.pages[PAGE] = gives("text")
    assert Web().read(PAGE).text == "text"


@pytest.mark.parametrize("status", [400, 401, 403, 429, 500, 503])
def test_if_robots_txt_fails_nothing_is_read(internet, status):
    internet.pages[ROBOTS] = gives(status=status)
    internet.pages[PAGE] = gives("text")
    reader = Web()
    assert problem(PAGE, reader) == web.REFUSED.format(status=status)
    assert problem("http://example.com/2", reader) == web.REFUSED.format(status=status)
    assert internet.asked == [ROBOTS]


def test_robots_txt_can_be_somewhere_else(internet):
    internet.pages[ROBOTS] = moves("http://www.example.com/robots.txt")
    internet.pages["http://www.example.com/robots.txt"] = rules(
        "User-agent: *", "Disallow: /"
    )
    assert problem(PAGE) == web.ROBOTS


def test_a_very_long_robots_txt_counts_up_to_a_limit(internet):
    lines = ["User-agent: *", "Disallow: /page", "#" * MOST_ROBOTS, "Allow: /page"]
    internet.pages[ROBOTS] = rules(*lines)
    assert problem(PAGE) == web.ROBOTS


@pytest.mark.parametrize(
    ("lines", "url", "allowed"),
    [
        ("", "/a", True),
        ("User-agent: *\nDisallow:", "/a", True),
        ("User-agent: *\nDisallow: /", "/", False),
        ("User-agent: *\nDisallow: /a", "/ab", False),
        ("User-agent: *\nDisallow: /a/", "/ab", True),
        ("User-agent: *\nDisallow: /A", "/a", True),
        ("Disallow: /\nUser-agent: *", "/a", True),
        # The group that names the bot counts, and not the one for everybody.
        ("User-agent: *\nDisallow: /\nUser-agent: red-bot\nAllow: /", "/a", True),
        ("User-agent: RED-BOT\nDisallow: /\nUser-agent: *\nAllow: /", "/a", False),
        ("User-agent: RED-BOT/2.0\nDisallow: /", "/a", False),
        ("User-agent: red\nDisallow: /", "/a", True),
        ("User-agent: other\nUser-agent: *\nDisallow: /", "/a", False),
        ("User-agent: *\nUser-agent: other\nDisallow: /", "/a", False),
        ("User-agent: other\nDisallow: /b\nUser-agent: *\nDisallow: /a", "/b", True),
        ("User-agent: *\nDisallow: /b\nUser-agent: *\nDisallow: /a", "/b", False),
        # The longest rule wins. Between two equal ones, the one that allows.
        ("User-agent: *\nDisallow: /a\nAllow: /a/b", "/a/b/c", True),
        ("User-agent: *\nAllow: /a\nDisallow: /a/b", "/a/b/c", False),
        ("User-agent: *\nDisallow: /a\nAllow: /a", "/a", True),
        # Any text and the end.
        ("User-agent: *\nDisallow: /*.pdf$", "/a/b.pdf", False),
        ("User-agent: *\nDisallow: /*.pdf$", "/a/b.pdf?x", True),
        ("User-agent: *\nDisallow: /a$", "/a", False),
        ("User-agent: *\nDisallow: /a$", "/ab", True),
        ("User-agent: *\nDisallow: /*/x*/y", "/1/x2/y3", False),
        ("User-agent: *\nDisallow: /*/x*/y", "/x2/y3", True),
        ("User-agent: *\nDisallow: /a*a$", "/a", True),
        ("User-agent: *\nDisallow: /*?q=", "/s?q=1", False),
        # The same letter can be written in two ways.
        ("User-agent: *\nDisallow: /%7Ejoe", "/~joe/a", False),
        ("User-agent: *\nDisallow: /año", "/a%C3%B1o", False),
        # Comments, spaces, capital letters and lines that mean nothing.
        (
            "\ufeffuser-AGENT : * # all\r\nCrawl-delay: 5\r\nDISALLOW : /a # b",
            "/a",
            False,
        ),
        ("User-agent: *\nSitemap: http://a.com/\nDisallow: /a", "/a", False),
        ("User-agent: *\n\n\nDisallow: /a", "/a", False),
    ],
)
def test_the_rules_of_robots_txt(lines, url, allowed):
    assert Robots(lines).allow(f"http://example.com{url}") is allowed


# --------------------------------------------------------------------- sizes and times


def test_the_biggest_page(internet):
    internet.pages[PAGE] = gives("x" * MOST_BYTES)
    assert len(Web().read(PAGE).text) == MOST_BYTES
    internet.pages[PAGE] = gives("x" * (MOST_BYTES + 1))
    assert problem(PAGE) == web.TOO_BIG


def test_a_small_file_that_becomes_a_huge_page(internet):
    small = gzip.compress(b"x" * 50 * MOST_BYTES)
    assert len(small) < MOST_BYTES / 10
    internet.pages[PAGE] = gives(small, Content_Encoding="gzip")
    tracemalloc.start()
    try:
        assert problem(PAGE) == web.TOO_BIG
        assert tracemalloc.get_traced_memory()[1] < 5 * MOST_BYTES
    finally:
        tracemalloc.stop()


def test_a_compressed_page(internet):
    packed = gzip.compress("Año".encode())
    internet.pages[PAGE] = gives(packed, Content_Encoding="gzip")
    assert Web().read(PAGE).text == "Año"
    internet.pages[PAGE] = gives(packed[:-9], Content_Encoding="gzip")
    assert problem(PAGE) == web.NO_CONNECTION
    internet.pages[PAGE] = gives("not packed", Content_Encoding="gzip")
    assert problem(PAGE) == web.NO_CONNECTION
    internet.pages[PAGE] = gives(packed, Content_Encoding="br")
    assert problem(PAGE) == web.NOT_TEXT


def test_a_page_in_pieces(internet):
    """Many sites do not say the size, and send each piece with its own."""
    start = "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nTransfer-Encoding: chunked\r\n\r\n"
    pieces = "5\r\nhello\r\n7\r\n, world\r\n"
    for end, expected in (("0\r\n\r\n", "hello, world"), ("", web.NO_CONNECTION)):
        sent = f"{start}{pieces}{end}".encode()
        internet.pages[PAGE] = lambda handler: handler.wfile.write(sent)
        if end:
            assert Web().read(PAGE).text == expected
        else:
            assert problem(PAGE) == expected


def test_a_page_that_is_cut(internet):
    internet.pages[PAGE] = gives("half", Content_Length="100")
    assert problem(PAGE) == web.NO_CONNECTION


@pytest.mark.parametrize(
    "slow",
    [
        never_answers,
        drips(b""),
        drips(b"HTTP/1.0 200 OK\r\nX-Header: "),
        drips(b"HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n\r\n"),
    ],
    ids=["silent", "status", "header", "body"],
)
@pytest.mark.parametrize("url", [PAGE, ROBOTS], ids=["page", "robots"])
def test_a_slow_page_does_not_stop_the_bot(internet, monkeypatch, url, slow):
    monkeypatch.setattr(web, "PATIENCE", 0.4)
    internet.pages[url] = slow
    start = time.monotonic()
    assert problem(PAGE) == web.TOO_SLOW
    assert time.monotonic() - start < 2


def test_the_text_of_an_error_is_not_read(internet):
    internet.pages[PAGE] = drips(b"HTTP/1.0 404 No\r\nContent-Type: text/html\r\n\r\n")
    start = time.monotonic()
    assert problem(PAGE) == web.REFUSED.format(status=404)
    assert time.monotonic() - start < 2


def test_a_name_that_takes_forever(internet, monkeypatch):
    monkeypatch.setattr(web, "PATIENCE", 0.2)
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *_, **__: time.sleep(5))
    assert problem(PAGE) == web.TOO_SLOW


def test_the_limits():
    sizes = (web.MOST_BYTES, web.MOST_ROBOTS, web.MOST_HOPS)
    assert sizes == (3_000_000, 500_000, 5)
    assert (web.PATIENCE, web.WAIT, web.PAUSE) == (30, 8, 1)


# ------------------------------------------------------------------------- what it is


@pytest.mark.parametrize(
    "kind", ["application/pdf", "image/png", "video/mp4", "", None]
)
def test_only_text(internet, kind):
    internet.pages[PAGE] = gives("text", kind)
    assert problem(PAGE) == web.NOT_TEXT


@pytest.mark.parametrize("status", [204, 206, 304, 400, 403, 404, 429, 500, 503])
def test_errors_of_the_site(internet, status):
    internet.pages[PAGE] = gives("private words", status=status)
    assert problem(PAGE) == f"the site answered with error {status}"


@pytest.mark.parametrize(
    ("body", "kind"),
    [
        ("Año".encode(), "text/html"),
        ("Año".encode("latin-1"), "text/html; charset=ISO-8859-1"),
        ("Año".encode("cp1252"), 'Text/HTML; Charset="windows-1252"'),
        ("Año".encode(), "text/html; charset=nonsense"),
        ("Año".encode(), "text/html; charset=punycode"),
        ("Año".encode(), "text/html; charset=ascii"),
    ],
)
def test_the_letters_of_a_page(internet, body, kind):
    internet.pages[PAGE] = gives(body, kind)
    assert Web().read(PAGE).text == "Año"


@pytest.mark.parametrize(
    ("charset", "body"), [("punycode", "Ao-hja"), ("unicode_escape", "\\u0041")]
)
def test_unusual_ways_to_write_letters_do_not_count(internet, charset, body):
    assert body.encode().decode(charset) != body
    for page in (
        gives(body, f"text/html; charset={charset}"),
        gives(f"<meta charset={charset}>{body}"),
    ):
        internet.pages[PAGE] = page
        assert Web().read(PAGE).text.endswith(body)


def test_a_page_can_say_its_own_letters(internet):
    page = '<html><head><meta charset="iso-8859-1"></head>Año'
    internet.pages[PAGE] = gives(page.encode("latin-1"))
    assert Web().read(PAGE).text == page


def test_an_error_of_the_bot_is_not_hidden(internet, monkeypatch):
    internet.pages[PAGE] = gives("text")
    monkeypatch.setattr(web, "_decode", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        Web().read(PAGE)
