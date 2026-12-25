"""Phase 1 forecasts: fixed placeholders that prove each question type works.

They are not predictions. Phase 2 replaces `fixed_forecast`; `curve` stays.
"""

from forecasting_tools.data_models.questions import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)

from red_bot.curves import curve_from_percentiles, value_at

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
    values = {p: value_at(question, place) for p, place in places.items()}
    return curve_from_percentiles(question, values)
