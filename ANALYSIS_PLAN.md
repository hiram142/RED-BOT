# Analysis plan: does the statistical motor help?

> **Draft, not in force yet.** The team will freeze this plan before the bot forecasts its first question of the Spring 2027 season, which opens on January 25, 2027. Until then it can change.

RED-BOT averages the forecasts of three AI models. When a question about a number has a public history of past values, the bot adds a fourth curve that comes only from that history. We call it the statistical motor, and its code is in [`red_bot/motor.py`](red_bot/motor.py).

This plan fixes in advance how we will find out if the motor improves the score. When the season ends we will publish the result here, whatever it is.

## What is compared

For each question that takes part, the bot records two forecasts at the same moment.

| Forecast | How it is made | Is it sent? |
|---|---|---|
| Without the motor | The average of the models' curves | No, only recorded |
| With the motor | 3/4 of that average and 1/4 of the motor's curve | Yes |

Both go in the bot's comment on the question, as the numbers that rebuild the two curves. Metaculus dates each comment and makes it public after the question closes, so anyone can check that both forecasts came before the outcome.

## Which questions take part

The comparison uses the [Spring 2027 FutureEval tournament](https://www.metaculus.com/tournament/spring-futureeval-2027/), from the first question that the bot forecasts after the plan is frozen. A question takes part if all of this is true before the forecast is sent:

1. It is numeric or discrete.
2. The bot found a public series of past values for it, and the series passes the seven rules below.
3. At least one model gave a valid curve.

After that, a question is left out only for one of these reasons:

- The site did not confirm the forecast or the comment.
- It was annulled, or it resolved as ambiguous.
- It had no resolution 30 days after the last question of the tournament closed.

The report will say how many numeric and discrete questions were left out, by rule and by reason.

Three cases, decided in advance:

- **Wrong series.** Nobody checks or corrects a series by hand. If the bot takes a wrong one and it passes the rules, the question stays, because the test is about the whole method.
- **Failed models.** If one or two models fail, the average uses the rest, and the motor still weighs 1/4.
- **MiniBench.** If the bot enters any round, those questions are reported apart. They do not count in the main result.

## The seven rules

The bot reports each series with its dates, values, unit, source and kind, and marks it if it has a clear season. The rules run in this order, and the first one that fails stops the motor.

1. **Data.** At least 13 values, all of them numbers, with a unit and a source. The motor uses the 13 most recent, which give 12 changes.
2. **Dates.** No two values share a date. A daily series has no gap longer than 5 days. In any other series, every gap is between 0.5 and 1.5 times the median gap.
3. **Units.** No positive value is more than 5 times the one before it, or less than a fifth of it. The last value is less than one range width away from the question's range.
4. **Season.** Series marked with a clear season, such as rain, travel or ice, stay out.
5. **Scale.** Counts, prices and indices use changes of the logarithm, if their values are all positive. Everything else uses plain differences.
6. **Distance.** The value that resolves the question is at most 3 steps after the last one known. If it is further away, the series keeps one of every *k* values, counting back from the last one, with the smallest *k* that works, and goes back to rule 1.
7. **Curve.** On the scale of rule 5, a Student-t with 11 degrees of freedom. Its center is the last value plus *h* times the average change. Its scale is *s*·√(*h* + *h*²/12). Here *h* is the number of steps, and *s* is the standard deviation of the 12 changes.

The rules leave some details open. The code settles them like this:

- Gaps, jumps and steps are measured on the 13 values in use. A series is daily when its median gap is one day.
- A step is the median gap. *h* is the time left divided by that gap, rounded to a whole number, and at least 1. Halves round up.
- A daily series with no weekend values, such as a stock price, counts its days from Monday to Friday. Holidays are not taken out.
- Rule 6 also leaves out a series that already covers the date of the question.
- Rule 7 also leaves out a series whose changes are all the same, or whose curve falls completely beyond a closed limit of the range.
- Each curve is adjusted to the site's rules on its own, before any average.

## The measure

For each question, *d* = ln(probability with the motor) − ln(probability without it). The probability is what each forecast gave to the outcome: the bucket where Metaculus places it, or the whole interval, if the question resolves to one. One unit of *d* is a nat. It is worth 50 points of peer score on that question, whatever the other bots do.

The main result is the average of *d*, with the same weight for every question, and its 90% interval. To get the interval, we resample the questions 10,000 times with replacement (NumPy's `default_rng(2027)`) and take percentiles 5 and 95 of the averages.

| 90% interval | What the report will say |
|---|---|
| All above zero | The motor helped |
| All below zero | The motor hurt |
| Contains zero | This season cannot tell |

## One look

The comparison is computed once, when every question that takes part has been resolved or left out. Until then nobody computes *d*, and the motor's weight does not change.

## What one season can show

The motor weighs 1/4, so it can never cost more than ln(4/3) = 0.288 nats on a question.

To see how much *d* varies, we used the closed numeric questions of early 2025 that Metaculus published in [aib-analysis](https://github.com/Metaculus/aib-analysis). Three template bots played the models and a fourth one played the motor. The standard deviation of *d* was about 0.15 nats. With other stand-ins for the motor it was between 0.07 and 0.23.

With 60 to 85 questions like those, an average difference of 0.04 nats, or 2 points of peer score per question, would leave zero outside the interval in 71 to 81 of every 100 seasons. Smaller differences will often look like none. With no real difference, the interval still leaves zero out in 12 of every 100 seasons, instead of the 10 that its name promises.

## Also reported, without conclusions

- The same interval, resampling whole series instead of single questions, because questions about the same series are not independent.
- The average of *d* by kind of series, by number of steps, and without the questions where a model failed.
- How often the outcome fell inside the 50% and 90% intervals of each curve: the motor, the average without it, and the average with it.

## Settings to freeze

| Setting | Value today |
|---|---|
| Models | Claude Opus 5.6, Gemini 4 Carbon and GPT-6.2 Sol |
| Answers | One per model and question, of at most 9,000 output tokens, reasoning included |
| Reasoning effort | Medium for Claude Opus 5.6; not decided for the other two |
| Failed model | Its answer was cut off or does not give a valid curve |
| Curve of each model | A Student-t with 4 degrees of freedom fitted to its percentiles, with a scale of at least 0.001 range widths |
| Weights | The same for every model, and 1/4 for the motor |

The frozen version will have its own tag in this repository, together with the script that computes the result.

## Changes after freezing

If a fault forces a change during the season, it will be written here with its date, its commit and the reason, before anyone computes the comparison. Forecasts already sent stay as they were. No changes yet.
