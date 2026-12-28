"""Team rules that the code enforces, so nobody has to remember them."""

from forecasting_tools.data_models.questions import MetaculusQuestion

TEST_AREA = "bot-testing-area"
TEST_AREA_ID = 32977

# Entering a tournament is a decision for the whole team. Any MiniBench of the
# season can earn credits for the next one, so a test run must never reach one.
ALLOWED_TOURNAMENTS = frozenset({TEST_AREA})

QUESTION_TYPES = ("binary", "multiple_choice", "numeric", "discrete")

MOST_PER_QUESTION = 0.75  # dollars, for all that one question needs in all its runs
MOST_TRIES = 6  # runs on the same question: one per half hour while it is open
MOST_TOKENS = 9000  # in one answer, with the model's reasoning

# Sites that the bot never opens or quotes, although their robots.txt allows it. The
# terms of the first three do not allow programs like this one, and the team has not read
# the others.
CLOSED_SITES = (
    "yahoo.com",
    "stlouisfed.org",  # FRED, ALFRED and their API
    "kalshi.com",
    "polymarket.com",
    "manifold.markets",
)


def is_closed(host: str) -> bool:
    """Whether a host is one of those sites, or a part of it."""
    return any(f".{host}".endswith(f".{site}") for site in CLOSED_SITES)


class NotAllowed(RuntimeError):
    """The run asked for something that the team has not approved."""


def require_allowed(tournament: str | int) -> None:
    if tournament not in ALLOWED_TOURNAMENTS:
        raise NotAllowed("only the bot testing area is allowed in phase 1")


def is_in_test_area(question: MetaculusQuestion) -> bool:
    """Checks the question itself, in case the site returns more than was asked."""
    found = []
    for group in (question.api_json.get("projects") or {}).values():
        found.extend(group if isinstance(group, list) else [group])
    return any(
        p.get("id") == TEST_AREA_ID or p.get("slug") == TEST_AREA
        for p in found
        if isinstance(p, dict)
    )
