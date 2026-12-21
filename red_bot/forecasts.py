"""Phase 1 forecasts: fixed placeholders that prove each question type works.

They are not predictions. Phase 2 replaces `fixed_forecast`; `curve` and
`value_at` stay.
"""

from forecasting_tools.data_models.numeric_report import (
    NumericDistribution,
    Percentile,
)
from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

# A probability, one probability per option, or the points of a cumulative curve.
Payload = float | dict[str, float] | list[float]

# Probability reached at each place in the question's range (0 = minimum, 1 = maximum).
FIXED_CURVE = {0.1: 0.30, 0.2: 0.36, 0.4: 0.46, 0.6: 0.54, 0.8: 0.64, 0.9: 0.70}


def fixed_forecast(question: MetaculusQuestion) -> Payload:
    if isinstance(question, BinaryQuestion):
        return 0.5
    if isinstance(question, MultipleChoiceQuestion):
        return {option: 1 / len(question.options) for option in question.options}
    if isinstance(question, NumericQuestion):  # also covers discrete questions
        return curve(question, FIXED_CURVE)
    raise TypeError("unsupported question type")


def curve(question: NumericQuestion, places: dict[float, float]) -> list[float]:
    """Turns percentiles, given as places in the range, into a curve the site accepts."""
    percentiles = [
        Percentile(percentile=p, value=value_at(question, place))
        for p, place in places.items()
    ]
    distribution = NumericDistribution.from_question(percentiles, question)
    return [point.percentile for point in distribution.get_cdf()]


def value_at(question: NumericQuestion, place: float) -> float:
    """The value at a place in the range. Handles the site's logarithmic scales."""
    low, high, zero = question.lower_bound, question.upper_bound, question.zero_point
    if zero is None:
        return low + (high - low) * place
    ratio = (high - zero) / (low - zero)
    return low + (high - low) * (ratio**place - 1) / (ratio - 1)
