"""Checks a forecast against the site's published rules before sending it.

The rules are the ones in the Metaculus API documentation, section "How to
generate a continuous cdf", and in the site's open source validation code.
Messages never include forecast values, because run logs are public.
"""

import math
from itertools import pairwise

from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from red_bot.forecasts import Payload

LOWEST, HIGHEST = 0.001, 0.999
NOT_A_NUMBER = "the curve has a value that is not a finite number"


def problems(question: MetaculusQuestion, payload: Payload) -> list[str]:
    """Returns what the site would reject. An empty list means it is valid."""
    if isinstance(question, BinaryQuestion):
        return [] if LOWEST <= payload <= HIGHEST else ["probability out of range"]
    if isinstance(question, MultipleChoiceQuestion):
        return _option_problems(question, payload)
    if isinstance(question, NumericQuestion):
        return _curve_problems(question, payload)
    return ["unsupported question type"]


def _option_problems(
    question: MultipleChoiceQuestion, payload: dict[str, float]
) -> list[str]:
    found = []
    if set(payload) != set(question.options):
        found.append("options do not match the question")
    if not all(LOWEST <= p <= HIGHEST for p in payload.values()):
        found.append("an option is out of range")
    if not math.isclose(sum(payload.values()), 1, abs_tol=1e-6):
        found.append("options do not add up to 1")
    return found


def _curve_problems(question: NumericQuestion, payload: list[float]) -> list[str]:
    # A NaN makes every comparison false, so the checks below would not see it.
    if not all(math.isfinite(p) for p in payload):
        return [NOT_A_NUMBER]
    outcomes = question.cdf_size - 1
    if len(payload) != question.cdf_size:
        return ["wrong number of points"]
    points = [round(p, 10) for p in payload]
    steps = [round(b - a, 9) for a, b in pairwise(points)]
    found = []
    if min(steps) < round(0.01 / outcomes, 9):
        found.append("the curve is too flat somewhere")
    if max(steps) > 0.2 * 200 / outcomes:
        found.append("the curve is too steep somewhere")
    if question.open_lower_bound and points[0] < LOWEST:
        found.append("an open lower bound needs probability below it")
    if not question.open_lower_bound and points[0] != 0:
        found.append("a closed lower bound allows nothing below it")
    if question.open_upper_bound and points[-1] > HIGHEST:
        found.append("an open upper bound needs probability above it")
    if not question.open_upper_bound and points[-1] != 1:
        found.append("a closed upper bound allows nothing above it")
    return found
