"""Reads public web pages, for the sources that a question cites.

The addresses come from the text of a question, so any of them could be a trap. The bot
only connects to public addresses, on the usual ports. It asks robots.txt first, says
who it is, and drops a page that is too big or too slow. It never sends a key, a cookie
or a password, and it never opens a site that is closed in `rules.py`.

Every reason is a fixed phrase without the address, because run logs are public.
"""

import http.client
import ipaddress
import queue
import re
import socket
import threading
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit

import certifi
import urllib3
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

from red_bot.rules import CLOSED_SITES

NAME = "RED-BOT"  # what robots.txt can call this bot
HEADERS = {
    "User-Agent": f"{NAME}/1.0 (+https://github.com/hiram142/RED-BOT)",
    "Accept": "text/html, text/csv, application/json, text/plain;q=0.9, */*;q=0.1",
    "Accept-Language": "en",
    "Accept-Encoding": "gzip",
}
PORTS = {"http": 80, "https": 443}
# A name or a number. With other letters, such as in "yahoo.com\.a.com", the function
# that checks an address and the one that opens it can understand different names.
HOST = re.compile(r"[a-z0-9._-]+|[a-f0-9.:]+")
MOST_BYTES = 3_000_000  # in one page, also after it is unpacked
MOST_ROBOTS = 500_000  # RFC 9309 asks to read at least 500 KiB of a robots.txt
MOST_HOPS = 5
PATIENCE = 30  # seconds for one page, with its robots.txt and its redirects
WAIT = 8  # seconds for one connection or for the next piece of an answer
PAUSE = 1.0  # seconds between two requests to the same site

READABLE = {
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/csv",
    "application/csv",
    "text/tab-separated-values",
    "application/json",
    "text/json",
}

# Only these are used to read a page. Python knows others, and with some of them a page
# could keep the bot busy for minutes.
CHARSETS = (
    r"utf-?(8|16)|(us-)?ascii|iso-?8859-\d+|latin-?1|(windows|cp)-?125\d|"
    r"gb(k|2312|18030)|big5|shift[_-]jis|euc-(jp|kr)|koi8-[ru]"
)

NOT_WEB = "its address is not a normal web address"
CLOSED = "the team has not approved its site"
NOT_PUBLIC = "its address is not public"
NO_ADDRESS = "its address does not exist"
NO_CONNECTION = "the connection failed"
TOO_SLOW = "it took too long"
TOO_BIG = "it is too big"
TOO_MANY_HOPS = "it redirects too many times"
ROBOTS = "its robots.txt does not allow it"
REFUSED = "the site answered with error {status}"
NOT_TEXT = "it is a kind of file that the bot does not read"


class Unread(Exception):
    """Why a page was not read. The reason is safe to publish."""


@dataclass(frozen=True)
class Page:
    url: str  # where it was in the end, after any redirect
    kind: str  # the type that the site gives, such as text/html
    text: str


@dataclass(frozen=True)
class _Answer:
    status: int
    headers: urllib3.HTTPHeaderDict
    body: bytes


class Web:
    """One run's view of the web. It asks for each page only once."""

    def __init__(self):
        self._pages: dict[str, Page | Unread] = {}
        self._robots: dict[str, Robots | Unread] = {}
        self._last: dict[str, float] = {}  # when each site had its last request
        # This client does not read the environment, so no password or proxy that the
        # computer has can go out with a request.
        self._client = urllib3.PoolManager(ca_certs=certifi.where())
        self._client.pool_classes_by_scheme = {"http": _Plain, "https": _Secure}

    def read(self, url: str) -> Page:
        url = urldefrag(url).url
        deadline = time.monotonic() + PATIENCE
        return _once(
            self._pages, url, lambda: _in_time(lambda: self._read(url, deadline))
        )

    def _read(self, url: str, deadline: float) -> Page:
        for _ in range(MOST_HOPS + 1):
            _check(url)
            parts = urlsplit(url)
            site = f"{parts.scheme}://{parts.netloc}"
            robots = _once(self._robots, site, lambda: self._rules(site, deadline))
            if not robots.allow(url):
                raise Unread(ROBOTS)
            answer = self._get(url, deadline, MOST_BYTES)
            if answer.status == 200:
                kind, charset = _kind(answer.headers.get("Content-Type"))
                if kind not in READABLE:
                    raise Unread(NOT_TEXT)
                return Page(url, kind, _decode(answer.body, charset))
            url = _next(url, answer)
        raise Unread(TOO_MANY_HOPS)

    def _rules(self, site: str, deadline: float) -> "Robots":
        """The robots.txt of a site. Without the file, a site has no rules. If it does
        not answer, or it answers with another error, nothing of it is read."""
        where = f"{site}/robots.txt"
        for _ in range(MOST_HOPS + 1):
            answer = self._get(where, deadline, MOST_ROBOTS, cut=True)
            if answer.status == 200:
                return Robots(answer.body.decode("utf-8", "replace"))
            if answer.status in (404, 410):
                return Robots("")
            where = _next(where, answer)
        raise Unread(TOO_MANY_HOPS)

    def _get(self, url: str, deadline: float, most: int, cut: bool = False) -> _Answer:
        """One request. It never follows a redirect, so each step is checked."""
        host = _check(url)
        since = time.monotonic() - self._last.get(host, float("-inf"))
        time.sleep(max(0.0, PAUSE - since))
        try:
            response = self._client.request(
                "GET",
                url,
                headers=HEADERS,
                timeout=urllib3.Timeout(connect=WAIT, read=WAIT),
                retries=False,
                redirect=False,
                preload_content=False,
                decode_content=False,
            )
            with response:
                body = b""
                if response.status == 200:
                    body = _body(response, deadline, most, cut)
                return _Answer(response.status, response.headers, body)
        except (urllib3.exceptions.TimeoutError, TimeoutError):
            raise Unread(TOO_SLOW) from None
        except (
            urllib3.exceptions.HTTPError,
            http.client.HTTPException,
            zlib.error,
            OSError,
            ValueError,
        ):
            raise Unread(NO_CONNECTION) from None
        finally:
            self._last[host] = time.monotonic()


def _once(known: dict, key: str, find: Callable):
    """What `find` gives, or the reason why it could not, asked only the first time."""
    if key not in known:
        try:
            known[key] = find()
        except Unread as reason:
            known[key] = reason
    if isinstance(known[key], Unread):
        raise known[key]
    return known[key]


def _in_time(work: Callable):
    """What `work` gives, or the error that it raises, if it comes in time.

    A name that does not resolve, or a server that sends one letter now and then, could
    take hours. Python cannot stop that wait, so it happens in another thread, and the
    bot leaves it there.
    """
    done: queue.SimpleQueue = queue.SimpleQueue()

    def run() -> None:
        try:
            done.put((work(), None))
        except Exception as error:
            done.put((None, error))

    threading.Thread(target=run, daemon=True).start()
    try:
        found, error = done.get(timeout=PATIENCE)
    except queue.Empty:
        raise Unread(TOO_SLOW) from None
    if error:
        raise error
    return found


def _check(url: str) -> str:
    """The host of a normal web address. Anything else is refused."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise Unread(NOT_WEB) from None
    usual = PORTS.get(parts.scheme)
    if usual is None or port not in (None, usual):
        raise Unread(NOT_WEB)
    if parts.username is not None or parts.password is not None:
        raise Unread(NOT_WEB)
    host = (parts.hostname or "").rstrip(".")
    if not HOST.fullmatch(host):
        raise Unread(NOT_WEB)
    if any(f".{host}".endswith(f".{site}") for site in CLOSED_SITES):
        raise Unread(CLOSED)
    return host


def _next(url: str, answer: _Answer) -> str:
    where = answer.headers.get("Location")
    if answer.status not in (301, 302, 303, 307, 308) or not where:
        raise Unread(REFUSED.format(status=answer.status))
    return urldefrag(urljoin(url, where)).url


def _body(
    response: urllib3.HTTPResponse, deadline: float, most: int, cut: bool
) -> bytes:
    """The body, unpacked. The clock and the size are checked at every piece."""
    packing = response.headers.get("Content-Encoding", "identity").strip().lower()
    if packing not in ("identity", "gzip", ""):
        raise Unread(NOT_TEXT)
    unpack = zlib.decompressobj(wbits=31) if packing == "gzip" else None
    body = bytearray()
    while piece := response.read1(65536, decode_content=False):
        body += unpack.decompress(piece, most + 1 - len(body)) if unpack else piece
        if len(body) > most:
            if cut:
                return bytes(body[:most])
            raise Unread(TOO_BIG)
        if time.monotonic() > deadline:
            raise Unread(TOO_SLOW)
    if unpack and not unpack.eof:
        raise Unread(NO_CONNECTION)  # the end never came
    return bytes(body)


def _kind(header: str | None) -> tuple[str, str | None]:
    kind, *rest = (header or "").split(";")
    charset = re.search(
        r"charset\s*=\s*[\"']?([\w.:-]+)", ";".join(rest), re.IGNORECASE
    )
    return kind.strip().lower(), charset and charset[1]


def _decode(body: bytes, charset: str | None) -> str:
    if charset is None:
        said = re.search(
            rb"<meta[^>]+charset=[\"']?([\w.:-]+)", body[:4096], re.IGNORECASE
        )
        charset = said[1].decode() if said else "utf-8"
    if not re.fullmatch(CHARSETS, charset, re.IGNORECASE):
        charset = "utf-8"
    try:
        return body.decode(charset)
    except (LookupError, UnicodeDecodeError):
        return body.decode("utf-8", "replace")


# ------------------------------------------------------------- only public addresses


# All the public IPv6 addresses are in here today. Outside of it, some are private, and
# others carry an older address inside, which can be private too.
IPV6 = ipaddress.ip_network("2000::/3")
# It looks public, but in Azure, where some of GitHub's machines are, it leads to the
# service that controls the machine itself.
AZURE = ipaddress.ip_address("168.63.129.16")


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    known = ip.version == 4 or ip in IPV6
    return known and ip.is_global and not ip.is_multicast and ip != AZURE


def _connect(host: str, port: int, timeout: float) -> socket.socket:
    """Connects to a name. The address that is checked is the one that is used, so the
    name cannot change to a private one in between."""
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise Unread(NO_ADDRESS) from None
    addresses = [address for *_, address in found]
    if not all(is_public(address[0]) for address in addresses):
        raise Unread(NOT_PUBLIC)
    *others, last = addresses
    for address in others:
        try:
            return _dial(address, timeout)
        except OSError:
            continue
    return _dial(last, timeout)


def _dial(address: tuple, timeout: float) -> socket.socket:
    return socket.create_connection(address[:2], timeout)


class _PublicOnly(HTTPConnection):
    def _new_conn(self) -> socket.socket:
        return _connect(self._dns_host, self.port, self.timeout)


class _PublicOnlySecure(HTTPSConnection):
    def _new_conn(self) -> socket.socket:
        return _connect(self._dns_host, self.port, self.timeout)


class _Plain(HTTPConnectionPool):
    ConnectionCls = _PublicOnly


class _Secure(HTTPSConnectionPool):
    ConnectionCls = _PublicOnlySecure


# ----------------------------------------------------------------------- robots.txt


class Robots:
    """The rules of a site for this bot, as RFC 9309 says.

    The group that names this bot counts, or else the one for every bot. The longest
    rule that matches an address wins, and between two equal ones, the one that allows.
    """

    def __init__(self, text: str):
        groups: dict[str, list[tuple[str, bool]]] = {}
        names: list[str] = []
        open_ = False  # whether the next name joins the same group
        for line in text.lstrip("\ufeff").splitlines():
            key, colon, value = line.partition("#")[0].partition(":")
            key, value = key.strip().lower(), value.strip()
            if not colon:
                continue
            if key == "user-agent":
                names = [*names, value] if open_ else [value]
                open_ = True
                groups.setdefault(_token(value), [])
            elif key in ("allow", "disallow"):
                open_ = False
                if value:
                    for name in names:
                        groups[_token(name)].append((_plain(value), key == "allow"))
        self._rules = groups.get(NAME.lower(), groups.get("*", []))

    def allow(self, url: str) -> bool:
        parts = urlsplit(url)
        path = _plain((parts.path or "/") + (f"?{parts.query}" if parts.query else ""))
        found = [(len(rule), yes) for rule, yes in self._rules if _matches(rule, path)]
        return max(found, default=(0, True))[1]


def _token(name: str) -> str:
    """The name of a bot without its version: "RED-BOT/1.0" is "red-bot"."""
    return re.match(r"\*|[\w-]*", name)[0].lower()


def _plain(path: str) -> str:
    """One way to write each address, because %7E and ~ are the same."""
    return quote(unquote(path), safe="/?&=*$:@!'(),;+~")


def _matches(rule: str, path: str) -> bool:
    """Whether a rule covers a path. * is any text, and a last $ is the end."""
    ends = rule.endswith("$")
    first, *pieces = rule.removesuffix("$").split("*")
    if not path.startswith(first):
        return False
    at = len(first)
    if not pieces:
        return not ends or at == len(path)
    *middle, last = pieces
    for piece in middle:
        at = path.find(piece, at)
        if at < 0:
            return False
        at += len(piece)
    if ends:
        return path.endswith(last) and len(path) - len(last) >= at
    return path.find(last, at) >= 0
