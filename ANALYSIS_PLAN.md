# Analysis plan: does the statistical motor help?

> **Draft, not in force yet.** The team will freeze this plan before the bot forecasts its first question of the Spring 2027 season, which opens on January 25, 2027. Until then it can change.

RED-BOT averages the forecasts of three AI models. When a question about a number has a history of past values in a source that the team has approved, the bot adds a fourth curve that comes only from that history. We call it the statistical motor, and its code is in [`red_bot/motor.py`](red_bot/motor.py).

This plan fixes in advance how we will find out if the motor improves the score. When the season ends we will publish the result here, whatever it is.

## What is compared

For each question that takes part, the bot records two forecasts at the same moment.

| Forecast | How it is made | Is it sent? |
|---|---|---|
| Without the motor | The average of the models' curves | No, only recorded |
| With the motor | 3/4 of that average and 1/4 of the motor's curve | Yes |

Both go in the bot's comment on the question, in one line with the numbers that rebuild the two curves ([`red_bot/record.py`](red_bot/record.py)). Metaculus dates each comment and makes it public after the question closes, so anyone can check that both forecasts came before the outcome. The bot also leaves short notes about what each question cost. They have no forecast, and the comparison does not use them.

## Which questions take part

The comparison uses the [Spring 2027 FutureEval tournament](https://www.metaculus.com/tournament/spring-futureeval-2027/), from the first question that the bot forecasts after the plan is frozen. Questions that closed before that forecast do not count. A question takes part if all of this is true before the forecast is sent:

1. It is numeric or discrete.
2. The bot found a series of past values for it in an approved source, and the series passes the seven rules below.
3. At least one model gave a valid curve.

After that, a question is left out only for one of these reasons:

- The bot has no forecast that counts: it sent none, or it was withdrawn before the question closed.
- The bot's comment does not prove the two forecasts: it does not have them, as when it was lost and repaired later; it was edited; it came after the question closed; or its numbers do not rebuild the forecast that was sent.
- It was annulled, it resolved as ambiguous, or it resolved beyond a closed limit of the range, where no forecast can have any probability.
- It had no resolution 30 days after the official close of the tournament.

The report will say how many numeric and discrete questions were left out, by rule and by reason.

Three cases, decided in advance:

- **Wrong series.** Nobody checks or corrects a series by hand. If the bot takes a wrong one and it passes the rules, the question stays, because the test is about the whole method.
- **Failed models.** If one or two models fail, the average uses the rest, and the motor still weighs 1/4.
- **MiniBench.** If the bot enters any round, those questions are reported apart. They do not count in the main result.

## How the bot finds a series

Nobody chooses the series of a question, and no AI model takes part. The motor only takes series from sources that the team has approved, one by one. The other pages that a question cites are only text for the models. The list will be frozen with this plan, and today it has one source:

| Source | Its series | Which questions can use them |
|---|---|---|
| U.S. Treasury | Its [daily par yield curve rates](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve), in percent, for 11 maturities from 1 month to 30 years | The rules say that one of these numbers decides the question, either as a series of FRED from DGS1MO to DGS30, which repeat them, or as the par yield of the Treasury. Every page that the rules cite has the same numbers: FRED, the Treasury or the H.15 release of the Federal Reserve. If the question names two maturities, or its rules talk of an average, of a highest or a lowest value, or of a site that measures the yields in another way, there is no series |

The code of a source says what it measures, its unit and if it has a clear season ([`red_bot/treasury.py`](red_bot/treasury.py)). Then the bot looks in its tables for what the title of the question asks ([`red_bot/series.py`](red_bot/series.py)). If anything is in doubt, the question has no series.

- **The question** asks for one value, on one day, month, quarter or year. If its title asks for a highest or a lowest value, a change, a difference, what piles up until a date, or a day that is counted from another one, such as the one after a meeting, there is no series. "The ending value for these biweekly periods of Q1 2027? (Jan 25 - Feb 5)" asks for one day, February 5, 2027.
- **The table** has one column of dates, and those dates can only be read in one way. 01/02/2026 can be in January or in February, so a table with only dates like that one does not count.
- **The subject.** The name of the column, the title of its table and what the code says about the source have, together, all the words of the title of the question that tell one series from another. They can leave out its date, words such as "what" and "will", and general ones such as "price", "index" or "stock", if they keep more than half of the rest.
- **Another series.** Some words in the source make it a different one, unless the question says them too: "core", "real", "average", "change", "weekly", "per capita", "12-month", a group of people, a country or a state.
- **The column** of numbers has a name with words of the question or of its own source, or general ones such as "price" or "value". If several columns pass all these rules, the one with more words of the title of the question counts. If there is a tie, there is no series.
- **The unit.** If the question says one that the bot knows, such as percent, basis points or dollars, it is the one of the source. Thousands, millions and billions are in both or in none of them.
- **The date** of the question fits the calendar of the series: daily, weekly on the same day of the week, monthly, quarterly or yearly. A daily series that never has values on weekends has no answer for a Saturday or a Sunday. The day on which a value will be published is not its date.
- **The last values** are final. Those of the day of the forecast do not count, and neither do those of a month, a quarter or a year that has not ended.

The bot does not open some sites, because their terms of use do not allow programs like this one or the team has not read them. The list is in [`red_bot/rules.py`](red_bot/rules.py).

## The seven rules

The bot reports each series with its dates, values, unit, source and kind, and says if it has a clear season. The rules run in this order, and the first one that fails stops the motor.

1. **Data.** At least 13 values, all of them numbers, with a unit and a source. The motor uses the 13 most recent, which give 12 changes.
2. **Dates.** No two values share a date. A daily series has no gap longer than 5 days. In any other series, every gap is between 0.5 and 1.5 times the median gap.
3. **Units.** No positive value is more than 5 times the one before it, or less than a fifth of it. The last value is less than one range width away from the question's range.
4. **Season.** Series with a clear season, such as rain, travel or ice, stay out.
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

For each question, *d* = ln(probability with the motor) − ln(probability without it). The probability is what each forecast gave to the outcome. One unit of *d* is a nat. It is worth 50 points of peer score on that question, whatever the other bots do.

We take the probability as Metaculus does to score. It divides the range into equal buckets on the question's own scale, linear or logarithmic: 200 in a numeric question, and one per possible value in a discrete one. There is one more bucket below the range and another above it.

- An outcome inside the range counts in the bucket that holds it. The edge between two buckets belongs to the lower one, and the lowest value of the range to the first one.
- An outcome beyond the range counts in the bucket of that side.
- If the question resolves to an interval, each bucket counts in proportion to its part inside the interval.

The script checks itself against the site. For each question that takes part, it must get the same spot baseline score that Metaculus publishes for the forecast that was sent. If one is different, it stops without showing any result, until we explain the difference at the end of this plan.

The main result is the average of *d*, with the same weight for every question, and its 90% interval. To get the interval, we resample the questions 10,000 times with replacement (NumPy's `default_rng(2027)`) and take percentiles 5 and 95 of the averages.

| 90% interval | What the report will say |
|---|---|
| All above zero | The motor helped |
| All below zero | The motor hurt |
| Contains zero, or fewer than 30 questions took part | This season cannot tell |

The minimum is there because the interval is too narrow with few questions. In the 2025 data described below, with 10 questions and no real difference, it would leave zero out in 18 of every 100 seasons.

## One look

The comparison is computed once, when every question that takes part has been resolved or left out. Until then nobody computes *d*, and the motor's weight does not change. The script refuses to run before the official close of the tournament. It also refuses while a question that takes part has no resolution, until the 30 days are over.

## What one season can show

The motor weighs 1/4, so it can never cost more than ln(4/3) = 0.288 nats on a question.

To see how much *d* varies, we used the closed numeric questions of early 2025 that Metaculus published in [aib-analysis](https://github.com/Metaculus/aib-analysis). Three template bots played the models and a fourth one played the motor. The standard deviation of *d* was about 0.15 nats. With other stand-ins for the motor it was between 0.07 and 0.23.

With 60 to 85 questions like those, an average difference of 0.04 nats, or 2 points of peer score per question, would leave zero outside the interval in 71 to 81 of every 100 seasons. Smaller differences will often look like none. With no real difference, the interval still leaves zero out in 12 of every 100 seasons, instead of the 10 that its name promises.

## Also reported, without conclusions

- The same interval, resampling whole series instead of single questions, because questions about the same series are not independent. The bot names each series when it forecasts, from its source and its unit, and writes the name in the comment.
- The average of *d* by kind of series, by number of steps, and without the questions where a model failed.
- How often the outcome fell inside the 50% and 90% intervals of each curve: the motor, the average without it, and the average with it. An outcome counts at the middle of the probability that the curve gave to it.

## Settings to freeze

| Setting | Value today |
|---|---|
| Models | Claude Opus 5.6, Gemini 4 Carbon and GPT-6.2 Sol |
| Answers | One per model and question, of at most 9,000 output tokens, reasoning included |
| Reasoning effort | Medium for the three models. We will review it with the tokens of the first real test, before freezing |
| Sources | At most 5 pages per question, the ones that its rules cite. If the question names a yield of the U.S. Treasury, also the official file with its values. The models get at most 8,000 bytes of their text |
| Series for the motor | Only the ones of the approved sources: today, the U.S. Treasury |
| News | Two searches on AskNews: the last 48 hours with the title of the question, and the last 150 days with words that a short call to GPT-6.2 Sol chooses. The models get at most 5,000 bytes of them. The motor does not use them |
| Web | Before it answers, each model can search the web at most 3 times. It chooses the words of each search after it reads the results of the ones before, in a short answer of at most 1,500 tokens, with low reasoning effort. A search gives at most 5 results and 3,600 bytes of them, from Exa through OpenRouter. Each model only sees its own searches. The motor does not use them |
| Money | At most 0.75 dollars per question, counting all the runs. The searches can only use what the forecasts cannot need. If the first models wrote a lot, a later one can have a lower limit of tokens, but never under 6,000. A model that does not fit in what is left is not asked, and counts as failed |
| Failed model | It gave no complete answer, or its answer gives no valid curve with a center at most 10 range widths away |
| Curve of each model | A Student-t with 4 degrees of freedom fitted to its 10, 20, 40, 60, 80 and 90% percentiles, with a scale of at least 0.001 range widths |
| Weights | The same for every model, and 1/4 for the motor |

The script that computes the result is [`analyze.py`](analyze.py). The frozen version of the plan and of the script will have its own tag in this repository.

## Changes after freezing

If a fault forces a change during the season, it will be written here with its date, its commit and the reason, before anyone computes the comparison. Forecasts already sent stay as they were. No changes yet.
