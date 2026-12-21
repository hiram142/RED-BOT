"""Team rules that the code enforces, so nobody has to remember them."""

from forecasting_tools.data_models.questions import MetaculusQuestion

TEST_AREA = "bot-testing-area"
TEST_AREA_ID = 32977

# Entering a tournament is a decision for the whole team. The first MiniBench is
# the only one that counts for extra credits, so a test run must never reach it.
ALLOWED_TOURNAMENTS = frozenset({TEST_AREA})

QUESTION_TYPES = ("binary", "multiple_choice", "numeric", "discrete")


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
